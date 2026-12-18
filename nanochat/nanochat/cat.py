"""Single-device, compute-saving Gaussian Copula Assisted Training (CAT).

The conditional mean is exactly workbook equation (117) for the fitted global
covariance ``diag(D) + U @ U.T``. Parameter tensors are storage blocks, not
independent statistical models: every exact modeled coordinate contributes to
ONE shared latent solve. The default ``eligible`` domain models all eligible
transformer matrices jointly. Layer closure also models value-embedding matrices,
keeps ``lm_head`` exact, and leaves the input embedding and small forced
parameters outside the state. Matrix closure excludes forced-exact embeddings and
output heads from its statistical state. ``domain='all'`` includes all trainable
parameters.

Scalable fitting deliberately differs from the workbook's O(d**2) pair-count
estimator (118--119). A streaming, rank-truncated EMA covariance is fitted from
full-exact warmup/probe gradients only, using an (r+1)-square Gram eigenproblem.
Exact partial observations update marginal EMA means and variances only. A
separate full-probe mean centers covariance innovations. No predicted value is
ever a training observation. Storage is O(d*r); no d-square matrix is formed.

Freeze the selected inactive parameter closure BEFORE forward, keep the mask
through all accumulation microbatches, then call complete_step AFTER AMP
unscaling and BEFORE clipping/optimizer.step. Layer closure executes the inactive
prefix without autograd. Eligible inactive matrices receive CAT predictions, while
forced non-matrix parameters remain omitted from AdamW updates.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import re
from typing import Any

import torch
from torch import nn


@dataclass(frozen=True)
class CATConfig:
    method: str = "cat"
    domain: str = "eligible"
    active_fraction: float = 0.5
    rank: int = 4
    warmup_steps: int = 8
    refresh_interval: int = 32
    beta: float = 0.95
    ridge: float = 0.05
    variance_floor: float = 1e-12
    selector: str = "random"
    seed: int = 1337
    min_matrix_numel: int = 4096
    factor_dtype: str = "float32"
    chunk_size: int = 262144
    closure: str = "matrix"
    skip_inactive_layers: bool = False
    update_inactive: bool = True

    def __post_init__(self):
        if self.method not in {"cat", "zero", "last", "ema"}:
            raise ValueError("method must be cat, zero, last, or ema")
        if self.domain not in {"eligible", "all"}:
            raise ValueError("domain must be eligible or all")
        if not math.isfinite(self.active_fraction) or not 0 <= self.active_fraction <= 1:
            raise ValueError("active_fraction must be in [0, 1]")
        if not math.isfinite(self.beta) or not 0 <= self.beta < 1:
            raise ValueError("beta must be in [0, 1)")
        if not math.isfinite(self.ridge) or not 0 <= self.ridge <= 1:
            raise ValueError("ridge must be in [0, 1]")
        if (not math.isfinite(self.variance_floor)
                or not torch.finfo(torch.float32).tiny <= self.variance_floor <= torch.finfo(torch.float32).max):
            raise ValueError("variance_floor must be finite and within the float32 normal range")
        for key in ("rank", "warmup_steps", "refresh_interval", "min_matrix_numel", "chunk_size"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
        if self.rank < 1 or self.chunk_size < 1:
            raise ValueError("rank and chunk_size must be positive")
        if self.selector not in {"random", "cyclic", "window"}:
            raise ValueError("selector must be random, cyclic or window")
        if self.factor_dtype not in {"float32", "bfloat16"}:
            raise ValueError("factor_dtype must be float32 or bfloat16")
        if self.closure not in {"matrix", "layer"}:
            raise ValueError("closure must be matrix or layer")
        if not isinstance(self.skip_inactive_layers, bool):
            raise ValueError("skip_inactive_layers must be a boolean")
        if not isinstance(self.update_inactive, bool):
            raise ValueError("update_inactive must be a boolean")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or not 0 <= self.seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63)")


@dataclass
class _Block:
    name: str
    start: int
    end: int
    mean: torch.Tensor | None = None
    variance: torch.Tensor | None = None
    probe_mean: torch.Tensor | None = None
    factor: torch.Tensor | None = None
    observations: int = 0


class CATController:
    """Own exact-gradient acquisition and completion on an eager, single GPU model.

    Eligible matrices are ``transformer.h.<layer>.*.weight`` with two dimensions
    and at least ``min_matrix_numel`` entries. Layer closure adds each
    ``value_embeds.<layer>.weight`` matrix to this set. Matrix closure keeps
    noneligible parameters exact. Matrix closure selects ceil(fraction * eligible
    matrix count) matrices. Layer closure selects whole-layer suffixes within the
    requested budget. The cyclic selector occasionally covers the full layer
    stack so the estimator can observe every eligible matrix. Layer closure keeps
    ``lm_head.weight`` active, leaves the input embedding and small parameters
    omitted, and estimates inactive eligible matrices. Parameters outside the
    selected layer closure remain frozen unless CAT completes them.
    ``active_fraction=1`` bypasses all estimator allocation, fitting and
    completion for dense optimizer parity.

    State can be saved only between optimizer steps; model/optimizer/scaler and
    data/RNG state must be checkpointed by the trainer separately. An aborted
    step restores the selection RNG/cursor, parameter flags and clears grads.
    """

    _FORMAT_VERSION = 1

    def __init__(self, model: nn.Module, config: CATConfig):
        self.config = config
        self._tracks_estimator = config.method == "cat" or config.closure != "layer"
        self._estimator_enabled = self._tracks_estimator and config.update_inactive
        self.params = {name: p for name, p in model.named_parameters() if p.requires_grad}
        if not self.params:
            raise ValueError("CAT requires at least one trainable parameter")
        devices = {p.device for p in self.params.values()}
        if len(devices) != 1:
            raise ValueError("CATController supports one device only")
        self.device = next(iter(devices))
        self.eligible_names = tuple(
            name for name, p in self.params.items()
            if p.ndim == 2 and p.numel() >= config.min_matrix_numel
            and (
                re.match(r"^transformer\.h\.\d+\..*\.weight$", name)
                or (config.closure == "layer" and re.match(r"^value_embeds\.\d+\.weight$", name))
            )
        )
        eligible = set(self.eligible_names)
        self.forced_names = tuple(name for name in self.params if name not in eligible)
        self._layer_names: dict[int, tuple[str, ...]] = {}
        for name in self.params:
            match = re.match(r"^transformer\.h\.(\d+)\.", name)
            if match:
                self._layer_names.setdefault(int(match.group(1)), []).append(name)
        self._layer_names = {layer: tuple(names) for layer, names in self._layer_names.items()}
        self._layer_indices = tuple(sorted(self._layer_names))
        self._layer_eligible_names = {
            layer: tuple(name for name in names if name in eligible)
            for layer, names in self._layer_names.items()
        }
        self._layer_global_eligible_names = tuple(
            name for name in self.eligible_names
            if not name.startswith("transformer.h.")
            and not re.match(r"^value_embeds\.\d+\.weight$", name)
        )
        always_active = {
            "transformer.wte.weight", "lm_head.weight", "resid_lambdas",
            "x0_lambdas", "smear_gate.weight", "smear_lambda", "backout_lambda",
        }
        self._layer_always_active_names = tuple(
            name for name in self.params if name in always_active
        )
        self.total_parameters = sum(p.numel() for p in self.params.values())
        self.eligible_parameters = sum(self.params[n].numel() for n in self.eligible_names)
        self.forced_parameters = self.total_parameters - self.eligible_parameters
        self.modeled_parameters = (
            self.eligible_parameters
            if config.closure == "layer" or config.domain == "eligible"
            else self.total_parameters
        )
        self.active_matrix_count = math.ceil(config.active_fraction * len(self.eligible_names))
        self.active_layer_count = min(
            len(self._layer_indices),
            max(1, math.floor(config.active_fraction * len(self._layer_indices)))
        )
        self.bypass = (
            self.active_matrix_count == len(self.eligible_names)
            if config.closure == "matrix"
            else self.active_layer_count == len(self._layer_indices)
        )
        self._rng = torch.Generator(device="cpu").manual_seed(config.seed)
        self._cursor = 0
        self._layer_coverage_credit = 0.0
        self._layer_coverage_credit_before = 0.0
        self._pending = False
        self._step = -1
        self._rng_before: torch.Tensor | None = None
        self._cursor_before = 0
        self._virtual_gradients: dict[str, torch.Tensor] = {}
        self._virtual_ready = False
        self._virtual_scale = 1.0
        self.active_names = tuple(self.params)
        self.inactive_names: tuple[str, ...] = ()
        self._predicted_inactive_names: tuple[str, ...] = ()
        self.active_layer_indices: tuple[int, ...] = self._layer_indices
        self.full_steps = 0
        self.partial_steps = 0
        self.full_probe_count = 0
        self._rank = 0
        self._metadata: dict[str, Any] = {}
        self._factor_dtype = getattr(torch, config.factor_dtype)
        self.blocks: list[_Block] = []
        self._blocks_by_name: dict[str, list[_Block]] = {}
        self._active_blocks: list[_Block] = []
        self._inactive_blocks: list[_Block] = []
        self._observation_cache: list[tuple[_Block, torch.Tensor, torch.Tensor | None]] = []
        if not self.bypass and config.method != "zero" and self._estimator_enabled:
            for name, p in self.params.items():
                # Baselines only need state for matrices that can be missing.
                if name not in eligible and (
                        config.method != "cat" or config.domain == "eligible" or config.closure == "layer"):
                    continue
                for start in range(0, p.numel(), config.chunk_size):
                    end = min(start + config.chunk_size, p.numel())
                    block = _Block(name, start, end)
                    block.mean = torch.zeros(end - start, device=self.device, dtype=torch.float32)
                    if config.method == "cat":
                        block.variance = torch.zeros_like(block.mean)
                        block.probe_mean = torch.zeros_like(block.mean)
                        block.factor = torch.empty(end - start, 0, device=self.device, dtype=self._factor_dtype)
                    self.blocks.append(block)
        for block in self.blocks:
            self._blocks_by_name.setdefault(block.name, []).append(block)

    @property
    def estimator_bytes(self) -> int:
        return sum(
            tensor.numel() * tensor.element_size()
            for block in self.blocks
            for tensor in (block.mean, block.variance, block.probe_mean, block.factor)
            if tensor is not None
        )

    @property
    def estimated_max_state_bytes(self) -> int:
        """Persistent state at maximum rank; excludes temporary work buffers."""
        if self.bypass or self.config.method == "zero" or not self._estimator_enabled:
            return 0
        if self.config.method != "cat":
            return 4 * self.eligible_parameters
        element_size = torch.empty((), dtype=self._factor_dtype).element_size()
        return self.modeled_parameters * (12 + element_size * self.config.rank)

    def _select_layer_suffix(self, step: int, full: bool) -> set[int]:
        """Select layers while preserving full probes and configured coverage."""
        if full:
            return set(self._layer_indices)
        target = self.config.active_fraction * len(self._layer_indices)
        nominal = min(len(self._layer_indices), max(1, math.floor(target)))
        if self.config.skip_inactive_layers or self.config.selector == "window":
            extra_probability = max(0.0, target - nominal)
            self._layer_coverage_credit += extra_probability
            if (self._layer_coverage_credit + 1e-12 >= 1.0
                    and nominal < len(self._layer_indices)):
                self._layer_coverage_credit -= 1.0
                nominal += 1
            if self.config.skip_inactive_layers:
                return set(self._layer_indices[-nominal:])
            if self.config.selector == "random":
                indices = torch.randperm(len(self._layer_indices), generator=self._rng)
                return {self._layer_indices[i] for i in indices[:nominal].tolist()}
            start = (step * nominal) % len(self._layer_indices)
            return {
                self._layer_indices[(start + i) % len(self._layer_indices)]
                for i in range(nominal)
            }
        if (self.config.selector != "cyclic" or self.config.refresh_interval > 0
                or step == 0 or target <= 1
                or nominal >= len(self._layer_indices)):
            return set(self._layer_indices[-nominal:])
        base = max(1, nominal - 1)
        full_probability = (target - base) / (len(self._layer_indices) - base)
        self._layer_coverage_credit += full_probability
        if self._layer_coverage_credit >= 1.0:
            self._layer_coverage_credit -= 1.0
            count = len(self._layer_indices)
        else:
            count = base
        return set(self._layer_indices[-count:])

    def begin_step(self, step: int) -> dict[str, Any]:
        if self._pending:
            raise RuntimeError("complete_step or abort_step must finish the previous step")
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("step must be a nonnegative integer")
        if any(p.grad is not None for p in self.params.values()):
            raise RuntimeError("call optimizer.zero_grad(set_to_none=True) before begin_step")
        if any(not p.requires_grad for p in self.params.values()):
            raise RuntimeError("parameter trainability changed after CATController construction")
        self._step = step
        self._rng_before = self._rng.get_state()
        self._cursor_before = self._cursor
        self._layer_coverage_credit_before = self._layer_coverage_credit
        warmup = step < self.config.warmup_steps
        refresh = (self._tracks_estimator and not warmup and self.config.refresh_interval > 0
                   and (step - self.config.warmup_steps + 1) % self.config.refresh_interval == 0)
        full = self.bypass or (self._tracks_estimator and (warmup or refresh))
        if self.config.closure == "layer":
            selected_layers = self._select_layer_suffix(step, full)
            self.active_layer_indices = tuple(layer for layer in self._layer_indices if layer in selected_layers)
            selected = {
                name for layer in selected_layers
                for name in self._layer_eligible_names.get(layer, ())
            }
            active_closure_names = {
                name for layer in selected_layers
                for name in self._layer_names[layer]
            }
            active_closure_names.update(
                name for name in self.params
                if re.match(r"^value_embeds\.(\d+)\.", name)
                and int(re.match(r"^value_embeds\.(\d+)\.", name).group(1)) in selected_layers
            )
            if selected_layers == set(self._layer_indices):
                active_closure_names = set(self.params)
            else:
                active_closure_names.update(self._layer_global_eligible_names)
            active_closure_names.update(self._layer_always_active_names)
            self.inactive_names = tuple(
                name for name in self.params if name not in active_closure_names
            )
        elif self.config.selector == "random" and not full:
            indices = torch.randperm(len(self.eligible_names), generator=self._rng)
            selected = {self.eligible_names[i] for i in indices[:self.active_matrix_count].tolist()}
            self.active_layer_indices = self._layer_indices
            self.inactive_names = tuple(n for n in self.eligible_names if n not in selected)
        elif not full:
            n = len(self.eligible_names)
            selected = {self.eligible_names[(self._cursor + i) % n] for i in range(self.active_matrix_count)}
            self._cursor = (self._cursor + self.active_matrix_count) % n
            self.active_layer_indices = self._layer_indices
            self.inactive_names = tuple(n for n in self.eligible_names if n not in selected)
        else:
            selected = set(self.eligible_names)
            self.active_layer_indices = self._layer_indices
            self.inactive_names = ()
        inactive = set(self.inactive_names)
        self.active_names = tuple(n for n in self.params if n not in inactive)
        self._predicted_inactive_names = (
            tuple(name for name in self.inactive_names if name in self.eligible_names)
            if self._estimator_enabled else ()
        )
        self._inactive_blocks = [block for name in self._predicted_inactive_names
                                 for block in self._blocks_by_name.get(name, ())]
        self._active_blocks = [block for name in self.active_names
                               for block in self._blocks_by_name.get(name, ())]
        for name in self.inactive_names:
            self.params[name].requires_grad_(False)
        self._pending = True
        active_parameters = sum(self.params[n].numel() for n in self.active_names)
        self._metadata = {
            "cat_step": step,
            "full_exact": not self.inactive_names,
            "warmup": bool(warmup and self._tracks_estimator and not self.bypass),
            "refresh": bool(refresh and not self.bypass),
            "requested_active_fraction": self.config.active_fraction,
            "active_matrices": len(selected),
            "eligible_matrices": len(self.eligible_names),
            "active_matrix_fraction": len(selected) / max(len(self.eligible_names), 1),
            "active_parameters": active_parameters,
            "total_parameters": self.total_parameters,
            "eligible_parameters": self.eligible_parameters,
            "forced_parameters": self.forced_parameters,
            "estimator_domain": self.config.domain,
            "modeled_parameters": self.modeled_parameters,
            "actual_active_fraction": active_parameters / self.total_parameters,
            "closure": self.config.closure,
            "active_layers": self.active_layer_indices,
            "layer_count": len(self._layer_indices),
        }
        return dict(self._metadata)

    def _restore_flags(self):
        for name in self.inactive_names:
            self.params[name].requires_grad_(True)

    def abort_step(self):
        """Restore a failed/AMP-overflow step without learning from its gradients."""
        if not self._pending and not self._virtual_ready:
            return
        if self._pending:
            self._restore_flags()
        for p in self.params.values():
            p.grad = None
        if self._pending:
            self._rng.set_state(self._rng_before)
            self._cursor = self._cursor_before
            self._layer_coverage_credit = self._layer_coverage_credit_before
        self._pending = False
        self._virtual_gradients.clear()
        self._virtual_ready = False
        self._virtual_scale = 1.0
        self._observation_cache.clear()

    def _prediction(self, block: _Block, latent: torch.Tensor | None) -> torch.Tensor:
        """Return one block's completed gradient from the committed CAT state."""
        prediction = block.mean
        if latent is not None:
            prediction = prediction + block.factor.float() @ latent
        return prediction

    def virtual_gradients(self) -> dict[str, torch.Tensor]:
        """Return cached inactive CAT gradients prepared for the optimiser.

        The values are contiguous tensors in the matching parameter dtype keyed
        by parameter name. The mapping is valid only after
        ``complete_step(materialize=False)`` and is released by
        ``finish_virtual_step`` or ``abort_step``.
        """
        if not self._virtual_ready:
            raise RuntimeError("complete_step(materialize=False) must prepare virtual gradients")
        return self._virtual_gradients

    @torch.no_grad()
    def clip_grad_norm_(self, max_norm: float) -> torch.Tensor:
        """Clip exact and cached virtual gradients using one global L2 norm."""
        if not self._virtual_ready:
            raise RuntimeError("virtual gradients are not prepared")
        if not math.isfinite(max_norm) or max_norm <= 0:
            raise ValueError("max_norm must be finite and positive")
        total = torch.zeros((), device=self.device, dtype=torch.float32)
        for name in self.active_names:
            gradient = self.params[name].grad
            if gradient is not None:
                total.add_(gradient.float().square().sum())
        for gradient in self._virtual_gradients.values():
            total.add_(gradient.square().sum())
        norm = total.sqrt()
        if not torch.isfinite(norm).item():
            raise FloatingPointError("virtual gradient norm is not finite")
        scale = min(1.0, max_norm / (float(norm.item()) + 1e-6))
        for name in self.active_names:
            gradient = self.params[name].grad
            if gradient is not None:
                gradient.mul_(scale)
        self._virtual_scale = scale
        return norm

    def finish_virtual_step(self):
        """Release cached virtual gradients after the optimiser has applied them."""
        if not self._virtual_ready:
            raise RuntimeError("virtual gradients are not prepared")
        self._virtual_gradients.clear()
        self._virtual_ready = False
        self._virtual_scale = 1.0

    def _gradient(self, block: _Block) -> torch.Tensor:
        return self.params[block.name].grad.detach().reshape(-1)[block.start:block.end].float()

    def _diagonal(self, block: _Block) -> torch.Tensor:
        # Residual plus relative/absolute ridge, always strictly positive.
        energy = block.factor.float().square().sum(dim=1)
        residual = (block.variance - energy).clamp_min(0)
        return residual + self.config.ridge * block.variance + self.config.variance_floor

    @torch.no_grad()
    def _conditional_latent(self, exact_names: set[str]) -> tuple[torch.Tensor, dict[str, Any]]:
        """Solve (I + sum U_A' D_A^-1 U_A) z = sum U_A' D_A^-1 (g_A-mu_A)."""
        if not self._active_blocks:
            return (torch.zeros(self._rank, device=self.device, dtype=torch.float32),
                    {"minimum_active_diagonal": None, "latent_cholesky_pivot_ratio": None})
        matrix = torch.eye(self._rank, device=self.device, dtype=torch.float32)
        rhs = torch.zeros(self._rank, device=self.device, dtype=torch.float32)
        minimum_diagonal = None
        for block in self._active_blocks:
            factor = block.factor.float()
            diagonal = self._diagonal(block)
            weighted = factor / diagonal[:, None]
            matrix.addmm_(factor.T, weighted)
            rhs.add_(weighted.T @ (self._gradient(block) - block.mean))
            current_minimum = diagonal.min()
            minimum_diagonal = (current_minimum if minimum_diagonal is None else
                                torch.minimum(minimum_diagonal, current_minimum))
        chol, info = torch.linalg.cholesky_ex(matrix)
        valid = (info == 0) & torch.isfinite(chol).all()
        latent = torch.cholesky_solve(rhs[:, None], chol).squeeze(1)
        valid = valid & torch.isfinite(latent).all()
        if self.device.type == "cuda":
            torch._assert_async(valid, "CAT conditional latent prediction is not finite")
        elif not valid.item():
            raise FloatingPointError("CAT conditional latent prediction is not finite")
        # This is a Cholesky pivot diagnostic, not the eigenvalue condition number.
        pivots = chol.diagonal()
        return latent, {"minimum_active_diagonal": (float(minimum_diagonal.item())
                                                     if torch.isfinite(minimum_diagonal).item() else None),
                        "latent_cholesky_pivot_ratio": float((pivots.max() / pivots.min()).item())}

    @torch.no_grad()
    def _observation_candidates(self, block: _Block) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Use the identical bounded-workspace arithmetic in preflight and commit."""
        gradient = self._gradient(block)
        variance = None
        if block.observations == 0 or self.config.method == "last" or self.config.beta == 0:
            mean = gradient.clone()
            if self.config.method == "cat":
                variance = torch.zeros_like(block.variance)
        else:
            delta = gradient - block.mean
            mean = block.mean.clone().add_(delta, alpha=1 - self.config.beta)
            if self.config.method == "cat":
                variance = block.variance.clone().mul_(self.config.beta).addcmul_(
                    delta, delta, value=self.config.beta * (1 - self.config.beta))
        return mean, variance

    @torch.no_grad()
    def _preflight_observation_updates(self, exact_names: set[str]):
        """Catch finite-gradient moment overflow before ANY estimator mutation."""
        if self.config.method == "cat" and self._active_blocks:
            gradients = torch.cat([self._gradient(block) for block in self._active_blocks])
            means = torch.cat([block.mean for block in self._active_blocks])
            variances = torch.cat([block.variance for block in self._active_blocks])
            first_observation = torch.cat([
                torch.full((block.end - block.start,), block.observations == 0,
                           device=self.device, dtype=torch.bool)
                for block in self._active_blocks
            ])
            if self.config.beta == 0:
                candidate_means = gradients
                candidate_variances = torch.zeros_like(variances)
            else:
                reference_means = torch.where(first_observation, gradients, means)
                delta = gradients - reference_means
                candidate_means = torch.where(
                    first_observation, gradients, reference_means + delta * (1 - self.config.beta)
                )
                scaled_delta = delta * math.sqrt(self.config.beta * (1 - self.config.beta))
                candidate_variances = torch.where(
                    first_observation,
                    torch.zeros_like(variances),
                    variances * self.config.beta + scaled_delta.square(),
                )
            if not (torch.isfinite(candidate_means).all()
                    and torch.isfinite(candidate_variances).all()).item():
                raise FloatingPointError("CAT exact-observation moment update would overflow; state unchanged")
            offset = 0
            self._observation_cache = []
            for block in self._active_blocks:
                end = offset + block.end - block.start
                self._observation_cache.append((
                    block, candidate_means[offset:end], candidate_variances[offset:end]
                ))
                offset = end
            return
        checks = []
        candidates = []
        for block in self._active_blocks:
            mean, variance = self._observation_candidates(block)
            candidates.append((block, mean, variance))
            valid = torch.isfinite(mean).all()
            if variance is not None:
                valid = valid & torch.isfinite(variance).all()
            checks.append(valid)
        if checks and not torch.stack(checks).all().item():
            raise FloatingPointError("CAT exact-observation moment update would overflow; state unchanged")
        self._observation_cache = candidates

    @torch.no_grad()
    def _fit_full_probe(self):
        """Incremental truncated covariance with at most O(chunk_size * r) workspace."""
        if self.full_probe_count == 0 or self.config.beta == 0:
            for block in self.blocks:
                block.probe_mean.copy_(self._gradient(block))
                if self.config.beta == 0:
                    block.factor = block.factor.new_empty((block.end - block.start, 0))
            if self.config.beta == 0:
                self._rank = 0
            self.full_probe_count += 1
            return
        beta = self.config.beta
        alpha = 1 - beta
        width = self._rank + 1
        gram = torch.zeros(width, width, device=self.device, dtype=torch.float32)
        # C_new ~= beta*U*U' + beta*(1-beta)*delta*delta'. Gram compression
        # uses one shared eigenbasis across blocks, preserving cross-block factors.
        for block in self.blocks:
            innovation = self._gradient(block) - block.probe_mean
            augmented = torch.cat((block.factor.float() * math.sqrt(beta),
                                   innovation[:, None] * math.sqrt(beta * alpha)), dim=1)
            gram.addmm_(augmented.T, augmented)
        if not torch.isfinite(gram).all().item():
            raise FloatingPointError("CAT covariance Gram matrix overflowed; lower gradient scale")
        eigenvalues, eigenvectors = torch.linalg.eigh(gram * 0.5 + gram.T * 0.5)
        if not (torch.isfinite(eigenvalues).all() & torch.isfinite(eigenvectors).all()).item():
            raise FloatingPointError("CAT covariance eigendecomposition is nonfinite")
        next_rank = min(width, self.config.rank, self.modeled_parameters)
        projection = eigenvectors[:, -next_rank:]
        # Preflight the entire factor update with bounded workspace. This extra
        # streaming pass avoids partial estimator mutation on numerical overflow.
        checks = []
        for block in self.blocks:
            innovation = self._gradient(block) - block.probe_mean
            augmented = torch.cat((block.factor.float() * math.sqrt(beta),
                                   innovation[:, None] * math.sqrt(beta * alpha)), dim=1)
            candidate_factor = (augmented @ projection).to(self._factor_dtype)
            candidate_mean = block.probe_mean.clone().add_(innovation, alpha=alpha)
            checks.append(torch.isfinite(candidate_factor).all() & torch.isfinite(candidate_mean).all())
        if not torch.stack(checks).all().item():
            raise FloatingPointError("CAT factor update would overflow; state unchanged")
        for block in self.blocks:
            innovation = self._gradient(block) - block.probe_mean
            augmented = torch.cat((block.factor.float() * math.sqrt(beta),
                                   innovation[:, None] * math.sqrt(beta * alpha)), dim=1)
            block.factor = (augmented @ projection).to(self._factor_dtype)
            block.probe_mean.add_(innovation, alpha=alpha)
        self._rank = next_rank
        self.full_probe_count += 1

    @torch.no_grad()
    def _observe_exact(self, exact_names: set[str]):
        candidates = self._observation_cache
        if len(candidates) != len(self._active_blocks):
            raise RuntimeError("CAT observation candidates were not prepared")
        for block, mean, variance in candidates:
            block.mean.copy_(mean)
            if variance is not None:
                block.variance.copy_(variance)
            block.observations += 1
        self._observation_cache.clear()

    @torch.no_grad()
    def complete_step(self, materialize: bool = True) -> dict[str, Any]:
        """Complete missing gradients from PRE-step state, then fit exact data only.

        Existing exact gradient tensors are never replaced or changed. A
        Numerical FloatingPointError aborts before learning and clears gradients;
        the trainer must skip the optimizer step. Unrecoverable device/allocation
        failures during state commit require restoring a checkpoint. Check AMP overflow before this call when using a
        GradScaler. Predictions are unscaled gradients like the exact inputs.
        """
        if not self._pending:
            raise RuntimeError("begin_step must be called before complete_step")
        if not isinstance(materialize, bool):
            raise ValueError("materialize must be a boolean")
        self._restore_flags()
        if self.bypass:
            self._pending = False
            self.full_steps += 1
            return {**self._metadata, "covariance_rank": 0, "estimator_bytes": 0,
                    "full_probe_count": 0, "full_steps": self.full_steps, "partial_steps": self.partial_steps}
        exact_names = set(self.active_names)  # Snapshot BEFORE assigning any completions.
        inactive = set(self.inactive_names)
        try:
            missing = ([] if self.config.closure == "layer" else
                       [name for name in self.active_names if self.params[name].grad is None])
            if missing:
                raise RuntimeError(f"selected exact parameters have no gradients: {missing[:5]}")
            if any(self.params[name].grad is not None for name in self.inactive_names):
                raise RuntimeError("inactive parameters already have gradients; mask must precede forward")
            checks = [torch.isfinite(self.params[n].grad).all()
                      for n in self.active_names if self.params[n].grad is not None]
            if checks and not torch.stack(checks).all().item():
                raise FloatingPointError("nonfinite exact gradients; CAT step aborted without fitting")
            self._preflight_observation_updates(exact_names)
            health: dict[str, Any] = {}
            latent = None
            if (self.config.update_inactive and self._predicted_inactive_names
                    and self.config.method == "cat" and self._rank):
                latent, health = self._conditional_latent(exact_names)
            if materialize:
                if self.config.update_inactive:
                    for name in self._predicted_inactive_names:
                        # Completion writes flat slices. Preserve neither transposed nor
                        # channels-last strides: reshape() could otherwise write a copy.
                        self.params[name].grad = torch.zeros_like(self.params[name], memory_format=torch.contiguous_format)
                    if self.config.method != "zero" and self._inactive_blocks:
                        for block in self._inactive_blocks:
                            self.params[block.name].grad.reshape(-1)[block.start:block.end].copy_(
                                self._prediction(block, latent)
                            )
                    if self._predicted_inactive_names:
                        finite_predictions = torch.stack([
                            torch.isfinite(self.params[n].grad).all()
                            for n in self._predicted_inactive_names
                        ]).all()
                        if not finite_predictions.item():
                            raise FloatingPointError("nonfinite completed gradients; CAT step aborted without fitting")
            else:
                virtual_gradients = {}
                if self.config.update_inactive:
                    for name in self._predicted_inactive_names:
                        if self.config.method == "zero" or not self._inactive_blocks:
                            virtual_gradients[name] = torch.zeros(
                                self.params[name].numel(),
                                device=self.device,
                                dtype=self.params[name].dtype,
                            ).reshape(self.params[name].shape)
                        else:
                            virtual_gradients[name] = torch.empty(
                                self.params[name].numel(),
                                device=self.device,
                                dtype=torch.float32,
                            ).reshape(self.params[name].shape)
                    if self.config.method != "zero" and self._inactive_blocks:
                        for block in self._inactive_blocks:
                            virtual_gradients[block.name].reshape(-1)[block.start:block.end].copy_(
                                self._prediction(block, latent)
                            )
                    if virtual_gradients and not torch.stack([
                        torch.isfinite(gradient).all() for gradient in virtual_gradients.values()
                    ]).all().item():
                        raise FloatingPointError("nonfinite virtual gradients; CAT step aborted without fitting")
                self._virtual_gradients = virtual_gradients
                self._virtual_ready = True
            if (not self._predicted_inactive_names and self.config.method == "cat"
                    and self._estimator_enabled):
                self._fit_full_probe()
            self._observe_exact(exact_names)
        except Exception:
            self.abort_step()
            raise
        self._pending = False
        self.full_steps += int(not inactive)
        self.partial_steps += int(bool(inactive))
        return {**self._metadata, **health, "covariance_rank": self._rank,
                "estimator_bytes": self.estimator_bytes,
                "full_probe_count": self.full_probe_count,
                "full_steps": self.full_steps, "partial_steps": self.partial_steps}

    def state_dict(self) -> dict[str, Any]:
        """Return state; like nn.Module, tensor values share storage with the owner.

        Use copy.deepcopy(state_dict()) for an in-memory immutable snapshot, or
        serialize it immediately before continuing training.
        """
        if self._pending or self._virtual_ready:
            raise RuntimeError("checkpoint CAT only between completed optimizer steps")
        return {
            "version": self._FORMAT_VERSION,
            "config": asdict(self.config),
            "parameters": [(name, tuple(p.shape)) for name, p in self.params.items()],
            "rng": self._rng.get_state(), "cursor": self._cursor, "step": self._step,
            "layer_coverage_credit": self._layer_coverage_credit,
            "rank": self._rank, "full_steps": self.full_steps, "partial_steps": self.partial_steps,
            "full_probe_count": self.full_probe_count,
            "active_names": self.active_names, "inactive_names": self.inactive_names,
            "blocks": [{"name": b.name, "start": b.start, "end": b.end,
                        "observations": b.observations, "mean": b.mean,
                        "variance": b.variance, "probe_mean": b.probe_mean, "factor": b.factor}
                       for b in self.blocks],
        }

    def load_state_dict(self, state: dict[str, Any]):
        """Validate and stage the entire checkpoint before replacing live state."""
        if self._pending:
            raise RuntimeError("cannot load CAT state during a step")
        if state.get("version") != self._FORMAT_VERSION:
            raise ValueError("unsupported CAT checkpoint version")
        if state["config"] != asdict(self.config):
            raise ValueError("CAT checkpoint configuration differs from current configuration")
        if state["parameters"] != [(name, tuple(p.shape)) for name, p in self.params.items()]:
            raise ValueError("CAT checkpoint parameter names/shapes differ")
        if len(state["blocks"]) != len(self.blocks):
            raise ValueError("CAT checkpoint storage blocks differ")
        rank = state["rank"]
        if (isinstance(rank, bool) or not isinstance(rank, int)
                or not 0 <= rank <= min(self.config.rank, self.modeled_parameters)
                or ((self.bypass or self.config.method != "cat" or self.config.beta == 0) and rank != 0)):
            raise ValueError("invalid CAT checkpoint rank")
        for key in ("full_steps", "partial_steps", "full_probe_count", "cursor", "step"):
            value = state[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < (-1 if key == "step" else 0):
                raise ValueError(f"invalid CAT checkpoint {key}")
        if state["cursor"] >= max(len(self.eligible_names), 1):
            raise ValueError("invalid CAT checkpoint cursor")
        layer_coverage_credit = state.get("layer_coverage_credit")
        if (not isinstance(layer_coverage_credit, (float, int))
                or isinstance(layer_coverage_credit, bool)
                or not math.isfinite(layer_coverage_credit)
                or not 0 <= layer_coverage_credit < 1):
            raise ValueError("invalid CAT checkpoint layer coverage credit")
        if (state["full_probe_count"] > state["full_steps"]
                or rank > max(state["full_probe_count"] - 1, 0)):
            raise ValueError("invalid CAT checkpoint probe count/rank")
        active_names = tuple(state["active_names"])
        inactive_names = tuple(state["inactive_names"])
        inactive = set(inactive_names)
        if self.config.closure == "matrix":
            valid_inactive = inactive.issubset(self.eligible_names)
        else:
            valid_inactive = inactive.issubset(self.params)
            for layer, names in self._layer_names.items():
                layer_inactive = inactive.intersection(names)
                if layer_inactive and layer_inactive != set(names):
                    valid_inactive = False
        if (not valid_inactive
                or inactive_names != tuple(n for n in self.params if n in inactive)
                or active_names != tuple(n for n in self.params if n not in inactive)):
            raise ValueError("CAT checkpoint active/inactive parameter names differ")
        restored_rng = torch.Generator(device="cpu")
        try:
            restored_rng.set_state(state["rng"].detach().cpu())
        except (AttributeError, RuntimeError, TypeError) as exc:
            raise ValueError("invalid CAT checkpoint RNG state") from exc
        staged = []
        for block, saved in zip(self.blocks, state["blocks"]):
            if (block.name, block.start, block.end) != (saved["name"], saved["start"], saved["end"]):
                raise ValueError("CAT checkpoint block layout differs")
            observations = saved["observations"]
            if (isinstance(observations, bool) or not isinstance(observations, int)
                    or not 0 <= observations <= state["full_steps"] + state["partial_steps"]):
                raise ValueError("invalid CAT checkpoint observation count")
            values = {}
            for key in ("mean", "variance", "probe_mean", "factor"):
                value = saved[key]
                existing = getattr(block, key)
                if (value is None) != (existing is None):
                    raise ValueError(f"CAT checkpoint {key} is missing or unexpected")
                if value is not None:
                    shape = (block.end - block.start, rank) if key == "factor" else (block.end - block.start,)
                    if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
                        raise ValueError(f"CAT checkpoint {key} shape differs")
                    dtype = self._factor_dtype if key == "factor" else torch.float32
                    value = value.detach().to(device=self.device, dtype=dtype).clone()
                    if not torch.isfinite(value).all().item():
                        raise ValueError(f"CAT checkpoint {key} is nonfinite after dtype conversion")
                    if key == "variance" and (value < 0).any().item():
                        raise ValueError("CAT checkpoint variance is negative")
                values[key] = value
            staged.append((values, observations))
        for block, (values, observations) in zip(self.blocks, staged):
            for key, value in values.items():
                setattr(block, key, value)
            block.observations = observations
        self._rng = restored_rng
        self._cursor = state["cursor"]
        self._step = state["step"]
        self._layer_coverage_credit = float(layer_coverage_credit)
        self._rank = rank
        self.full_steps = state["full_steps"]
        self.partial_steps = state["partial_steps"]
        self.full_probe_count = state["full_probe_count"]
        self.active_names = active_names
        self.inactive_names = inactive_names
        self._predicted_inactive_names = (
            () if self.config.closure == "layer" else tuple(
                name for name in inactive_names if name in self.eligible_names
            ) if self._estimator_enabled else ()
        )
        self.active_layer_indices = tuple(
            layer for layer, names in self._layer_names.items()
            if not inactive.intersection(names)
        )
