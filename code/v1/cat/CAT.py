import torch
from torch.optim import Optimizer
import torch.nn as nn
from typing import Optional
import logging
from torch import Tensor

from cat.utils import EPS, Estimator



logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)



class LowRankEstimator(Estimator):
    def __init__(
                self, 
                total: int, 
                r_max: int,
                device: Optional[torch.device] = None
                ):
        super().__init__(total, device)
        self.total = total
        self.r_max:int = r_max
        self.device = device or torch.device('cpu')
        self.dtype = torch.float32
        self.cov:Tensor = torch.zeros((total, 0), dtype=self.dtype, device=self.device)  # start empty
        self.D:Tensor = torch.full((total,), float(EPS), dtype=self.dtype, device=self.device)  # D(0) = Ieps
        self.count:Tensor = torch.zeros(total, dtype=int, device=self.device)
        self._col = 0


    def __str__(self):
        return 'RankOneEstimator'


    def update(self, g: torch.Tensor, idx: torch.Tensor, update_all: bool = False):
        """
        Rank-one update with bounded memory.
        - Stores U in self.storage_dtype (fp16 on CUDA by default).
        - Performs matmuls in float32 for stability when needed.
        - When the column count exceeds r_max (proxy for rank > r_max),
        reduces U on CPU with QR and copies back to device in storage dtype.
        Returns: estimated flops for accounting (kept simple here).

        TODO: 
            - Consider using torch.linalg.eigh instead, as PSD holds and it is cheaper. 
        """
        # TODO: Mixed Precision caues fucky behaviour so I skip for now.
        #with torch.autocast(device_type="cuda", enabled=False):
        with torch.no_grad():
            online_covariance_rank:int = self.cov.shape[1]
            U_block:Tensor = self.cov[idx, :online_covariance_rank]
            active_gradient:Tensor = g.float()

            if online_covariance_rank == 0: # No cols, rank=0, first run.
                residual:Tensor = active_gradient
            else:
                # residual = diff to online projection. 
                residual:Tensor = active_gradient - (U_block @ (U_block.T @ active_gradient))

            if residual.norm() <= EPS: # Residual is Zero.
                return 2 * idx.numel()  # The covariance is perfect as she is, skip.
            else:
                residual: Tensor = residual / residual.norm()

            new_col = torch.zeros(self.total, 1, dtype=self.dtype, device=self.device)
            new_col[idx, 0] = residual
            new_cov:Tensor = torch.cat([self.cov, new_col], dim=1)
            
            if online_covariance_rank >= self.r_max:
                try:
                    cov_svd, singular_vals, _ = torch.linalg.svd(new_cov, full_matrices=False)
                except RuntimeError as e:
                    logger.debug("CUDA SVD failed, Put the bitch on the CPU. I know this is a Hacky AF Fix but i can't get around that CUDa thinks there is NaN's when there arent.")
                    cov_svd, singular_vals, _ = torch.linalg.svd(new_cov.cpu(), full_matrices=False)
                    cov_svd:Tensor = cov_svd.to(new_cov.device)
                    singular_vals:Tensor = singular_vals.to(new_cov.device)
                r_keep:int = min(self.r_max, singular_vals.shape[0])
                U_red:Tensor = cov_svd[:, :r_keep] * singular_vals[:r_keep].sqrt().unsqueeze(0)
            else:
                U_red:Tensor = new_cov

            self.cov:Tensor = U_red.to(self.device, dtype=self.dtype)

            flops = 0
            # Base operations that always occur:
            # - Computing norm: idx.numel() operations
            # - Vector normalization: idx.numel() operations
            flops += 2 * idx.numel()
            
            if self.cov.shape[1] > 1:
                # Matrix operations when U has existing columns:
                # - U_block.T @ g32: (self.cov.shape[1]-1) * idx.numel() operations
                # - U_block @ p: (self.cov.shape[1]-1) * idx.numel() operations  
                # - Subtraction g32 - (U_block @ p): idx.numel() operations
                flops += 2 * (self.cov.shape[1] - 1) * idx.numel() + idx.numel()
            
            if self.cov.shape[1] >= self.r_max:
                # SVD reduction when matrix is full
                # Approximate SVD cost: O(d * r^2)
                flops += self.total * self.r_max**2
        return flops


    def estimate(self, A: torch.Tensor, T: torch.Tensor, g_A: torch.Tensor, count: int):
        # Guard: if U has no columns, conditional mean is zero
        rank:int = self.cov.shape[1]
        if rank == 0:
            mean_T:Tensor = torch.zeros(T.numel(), device=self.device, dtype=g_A.dtype)
            return mean_T, 0

        # Ensure inputs are on correct device
        A:Tensor = A.to(self.device)
        T:Tensor = T.to(self.device)
        g_A:Tensor = g_A.to(self.device)

        # Rank-one Sherman–Morrison with fp32 compute
        d_inv:Tensor = 1.0 / (self.D[A] + 1e-8)                     # (|A|)
        cov_A:Tensor  = self.cov[A, :rank].float()                     # (|A|, rank)
        cov_S:Tensor  = self.cov[T, :rank].float()                     # (|T|, rank)
        z:Tensor    = d_inv * g_A.float()                           # (|A|,)

        W:Tensor = d_inv.unsqueeze(1) * cov_A                       # (|A|, rank)
        M:Tensor = torch.eye(rank, device=self.device) + cov_A.T @ W   # (rank, rank)
        b:Tensor = cov_A.T @ z                                      # (rank,)
        y:Tensor = torch.linalg.solve(M, b.unsqueeze(1)).squeeze(1) # (rank,)
        mean_T:Tensor = (cov_S @ y).to(g_A.dtype)                   # (|T|)

        # FLOP accounting
        m_A = A.numel()
        m_T = T.numel()
        
        # FLOPs for various operations:
        # - cov_A.T @ z: r * m_A operations
        # - torch.linalg.solve(M, b): approximately r^3 operations (LU decomposition)  
        # - cov_S @ y: r * m_T operations
        # - Additional overhead for matrix multiplications: cov_A.T @ W, etc.
        flops_cost = rank * m_A + rank**3 + rank * m_T + rank * m_A  # Extra r*m_A for W computation
        return mean_T, flops_cost


    def estimator_error(self):
        # TODO: Implement a proper error estimation for RankOneEstimator
        return 0.0



class CatOptimiser(Optimizer):
    def __init__(
                self, 
                params: list[nn.Parameter],
                lr: float, 
                a_t_pct: float,
                estimator_type:Estimator,
                T0_input: int = 0, 
                estimator_kwargs: dict = {},
                **kwargs
                ):
        defaults = dict(lr=lr)
        super().__init__(params, defaults)

        self.lr : float = lr
        self.a_t_pct : float = a_t_pct

        self.T0: torch.tensor = torch.tensor(float(T0_input))
        self.count: torch.tensor = torch.tensor(0.0)
        self.estimator: Estimator = None
        self._estimator_kwargs = estimator_kwargs

        # For later initialisation
        self._layer_shapes = []
        self._param_sizes = []
        self._total_params = 0
        self._init_flag = False
        self._estimator_type:str = estimator_type
        self._device = None


    def _initialize(self, params:list[nn.Parameter]):
        self._param_sizes:int = [p.numel() for p in params]                       # List of layer sizes
        self._layer_shapes = [p.shape for p in params]                            # List of layer shapes
        self._total_params = sum(self._param_sizes)                               # Total parameters
        self.A_size = max(int(self.a_t_pct * self._total_params), 1)              # Size of A set
        self._device = params[0].device if params else torch.device("cpu")
        
        # Move counters to the same device as parameters
        self.T0 = self.T0.to(self._device)
        self.count = self.count.to(self._device)
        
        self.estimator :Estimator = self._estimator_type(total=self._total_params, device=self._device, **self._estimator_kwargs)
        assert self.A_size > 0, "A_size must be greater than 0."
        self._init_flag = True


    def _check_warmup(self):
        # TODO: Implement the gamma check
        if self.count < 2:
            return


    @torch.no_grad()
    def step(self, closure=None):
        grads, params = [], []
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is not None:
                    grads.append(p.grad.view(-1))
                    params.append(p)
        if not grads:
            return 0 

        grad_vec = torch.cat(grads)
        if not self._init_flag:
            self._initialize(params)
        flops_cost = 0
        in_warmup = (self.T0 == 0) or (self.count < self.T0)

        if in_warmup:
            flops_cost += self.estimator.update(
                                                grad_vec, 
                                                torch.arange(self._total_params, device=self._device), 
                                                update_all=True
                                                )
            for g, p in zip(grads, params):
                p.sub_(self.lr * g.view_as(p))
            self.count += 1
            if self.T0 == 0:
                self._check_warmup()

            return flops_cost

        if not in_warmup:
            if abs(self.count - self.T0) < EPS:
                # Full Update on WarmedUp Optimsier
                flops_cost += self.estimator.update(
                                                    grad_vec, 
                                                    torch.arange(self._total_params, device=self._device), 
                                                    update_all=True
                                                    )

            idx = torch.randperm(self._total_params, device=self._device)
            A, T = idx[:self.A_size], idx[self.A_size:]

            g_A = grad_vec[A]

            flops_cost += self.estimator.update(g_A, A)
            g_T, est_cost = self.estimator.estimate(A, T, g_A, int(self.count.item()))
            flops_cost += est_cost
            g_est = torch.zeros_like(grad_vec)
            g_est[A] = g_A
            g_est[T] = g_T

            offset = 0
            for size, shape, p in zip(self._param_sizes, self._layer_shapes, params):
                p_update = g_est[offset:offset + size].view(shape)
                lr = self.param_groups[0]['lr']
                p.add_(-lr * p_update)
                offset += size

            self.count += 1
            return flops_cost


