from typing import Optional
import logging
from abc import ABC, abstractmethod
from enum import Enum
import math

import torch
from torch.optim import Optimizer
from torch import Tensor
import torch.nn as nn

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


EPS = 1e-6



def _check_finite(tensor: torch.Tensor, context: str) -> None:
    """
    Check if tensor contains only finite values (no NaN or Inf).
    Raises RuntimeError with descriptive message if non-finite values detected.
    
    Args:
        tensor: Tensor to check
        context: Description of where the check is happening for error messages
    """
    if not torch.isfinite(tensor).all():
        logger.warning(f"Non-finite values detected in {context}")
        raise RuntimeError(f"Non-finite values detected in {context}. "
                          f"This indicates numerical instability.")



class Estimator(ABC):
    def __init__(self, total: int, device: Optional[torch.device] = None):
        self.total = total
        self.device = device or torch.device('cpu')
        pass


    def __str__(self):
        return self.__class__.__name__.split('.')[-1].split("'")[0]


    @abstractmethod
    def update(self, gradient: Tensor, indexes_to_apply: Tensor, update_all: bool = False)->int:
        """
        Input:
            - gradient: a tensor of values to update the estimator with len == indexes_to_apply.
            - indexes_to_apply: a tensor of indices that were observed.
            - update_all: 
                if True, know that len(gradient) == len(indexes_to_apply) == total
                if False, len(gradient) == len(indexes_to_apply) != total
        Output:
            - flops_cost: int, number of flops used in the update.
        """
        return None # return flops_cost


    @abstractmethod
    def estimate(self, A: Tensor, T: Tensor, g_A: Tensor, count: int):
        return None # return estimation_of_T, flops_cost


    @abstractmethod
    def get_parameter_variances() -> torch.Tensor:
        """
        Calculate parameter variances based on the current covariance estimation.
        
        Returns:
            torch.Tensor: Variances for each parameter, shape (total,)
        """
        return None



class Selector(Enum):
    """
    Parameter selection strategy for CAT optimiser.
    
    RANDOM: Randomly sample parameters (default behavior)
    MIN_VAR: Sample parameters with lowest variance according to estimator
    """
    RANDOM = "random"
    MIN_VAR = "min_var"
    MAX_VAR = "max_var"



class LowRankEstimator(Estimator):
    def __init__(
                self, 
                total: int, 
                r_max: int,
                update_method: str = 'ns',
                momentum: float = None,
                device: Optional[torch.device] = None,
                D_min: float = EPS,
                D_max: float = 1e3,
                residual_abs_tol: float = 1e-12,
                residual_rel_tol: float = 1e-3,
                max_rank_per_update: int = None,
                eig_tol: float = 1e-4,
                zero_grad_tol: float = 0.0,
                constant_grad_rel_tol: float = EPS,
                constant_grad_corr_tol: float = 1 - EPS
                ):
        super().__init__(total, device)
        self.total = total
        self.r_max:int = r_max
        self.device = device or torch.device('cpu')
        self.dtype = torch.float32
        
        # Numerical Safety Parameters
        # Diaginal varience clamping
        self.D_min = D_min
        self.D_max = D_max
        if self.D_min > self.D_max: 
            raise ValueError(f"D_min ({self.D_min}) must be <= D_max ({self.D_max})")
        # Residual tolerances for skipping negligible new columns
        self.residual_abs_tol = residual_abs_tol
        self.residual_rel_tol = residual_rel_tol
        # Eigenvalue/singular value thresholding for SVD/QR reduction
        # Discards numerically dead directions that contribute only noise
        self.eig_tol = eig_tol
        # Constant/near-constant gradient detection
        # Prevents adding multiple nearly identical columns when gradients are constant
        self.zero_grad_tol = zero_grad_tol
        self.constant_grad_rel_tol = constant_grad_rel_tol
        self.constant_grad_corr_tol = constant_grad_corr_tol
        # Limit effective rank per update to prevent singular Gram matrices
        # When active_size < online_covariance_rank, the Gram matrix G = U_block^T @ U_block becomes singular. 
        # This limits columns used to min(rank, active_size, max_rank_per_update)
        self.max_rank_per_update = max_rank_per_update  # None means no extra limit beyond active_size


        # Init the actual stuff now.
        self.cov:Tensor = torch.zeros((total, 0), dtype=self.dtype, device=self.device)  # start empty
        self.D:Tensor = torch.full((total,), float(EPS), dtype=self.dtype, device=self.device)  # D(0) = I * eps
        self.D.clamp_(min=self.D_min, max=self.D_max)# Clamp D to [D_min, D_max] after initialisation
        self.count:Tensor = torch.zeros(total, dtype=int, device=self.device)
        self.update_method:str = update_method

        self.momentum = momentum
        if self.momentum is not None:
            self.mean = torch.zeros(total, dtype=self.dtype, device=self.device)
        else:
            self.mean: Optional[Tensor] = None
        self._col = 0

        # Some design choices.
        self.normalise:bool = False
        self.do_gram_schmidt:bool = True
        self.diagonalise_on_residual = True
    

    def _reduce_covariance(self, new_cov: Tensor) -> Tensor:
        # Sanity check: ensure new_cov has no NaN/Inf before expensive linear algebra
        _check_finite(new_cov, "new_cov in _reduce_covariance")
        
        if self.update_method == "svd":
            return self._reduce_svd(new_cov)
        elif self.update_method == "ns":
            return self._reduce_newton_schulz(new_cov)
        elif self.update_method == "qr":
            return self._reduce_qr(new_cov)
        else:
            raise ValueError(f"Unknown update_method: {self.update_method}")


    def _reduce_svd(self, new_cov: Tensor) -> Tensor:
        """
        SVD-based reduction (keeps singular value scaling).
        """
        try:
            cov_svd, singular_vals, _ = torch.linalg.svd(new_cov, full_matrices=False)
        except RuntimeError as e:
            logger.debug(f"CUDA SVD failed, falling back to CPU SVD: {str(e)}")
            cov_svd, singular_vals, _ = torch.linalg.svd(new_cov.cpu(), full_matrices=False)
            cov_svd = cov_svd.to(new_cov.device)
            singular_vals = singular_vals.to(new_cov.device)

        # Apply eigenvalue thresholding to discard dead dims
        max_sing = singular_vals.max()
        tol = self.eig_tol * max_sing.clamp_min(1.0)
        keep_mask = singular_vals > tol
        num_keep = int(keep_mask.sum().item())
        
        if num_keep == 0:
            # Fallback: keep at least the dominant singular vector if max_sing > 0
            if max_sing > 0:
                num_keep = 1
            else:
                # All singular values are zero so cov unchanged
                return self.cov
        
        r_keep: int = min(self.r_max, num_keep)
        U_red: Tensor = cov_svd[:, :r_keep] * singular_vals[:r_keep].unsqueeze(0)
        return U_red


    def _reduce_qr(self, new_cov: Tensor) -> Tensor:
        """
        QR-based covariance factor reduction.

        Given R = new_cov (d x k), we write R = Q R_up (thin QR).
        Covariance is R R^T = Q (R_up R_up^T) Q^T.
        We eigen-decompose the small (k x k) matrix S = R_up R_up^T and keep
        the top r_max components:
            S = V lambda V^T  =>  U = Q V_r lambda_r^{1/2}  so that  U U^T = R R^T.
        """
        R = new_cov                                        # (d, k)
        Q, R_up = torch.linalg.qr(R, mode="reduced")       # Q: (d, k), R_up: (k, k)

        # Small symmetric PSD matrix in subspace
        S = R_up @ R_up.T                                  # (k, k)

        # Eigen-decomposition (cheaper than full SVD on d x k)
        eigvals, eigvecs = torch.linalg.eigh(S)            # ascending order

        # Sort eigvals descending
        idx = torch.argsort(eigvals, descending=True)
        eigvals = eigvals[idx]
        eigvecs = eigvecs[:, idx]                          # (k, k)

        # Apply eigenvalue thresholding to discard numerically dead directions
        max_eig = eigvals.max()
        tol = self.eig_tol * max_eig.clamp_min(1.0)
        keep_mask = eigvals > tol
        num_keep = int(keep_mask.sum().item())
        
        if num_keep == 0:
            if max_eig > 0:
                num_keep = 1
            else:
                return self.cov
        
        r_keep = min(self.r_max, num_keep)
        eigvals_r = eigvals[:r_keep].clamp_min(0.0)        # avoid tiny negative numerics
        V_r = eigvecs[:, :r_keep]                          # (k, r_keep)

        # Eigenvectors in original d-dim space
        Q_sub = Q @ V_r                                    # (d, r_keep)

        # Covariance factor: U so that U U^T = R R^T
        U_red = Q_sub * eigvals_r.sqrt().unsqueeze(0)      # scale columns by sqrt lambda_i

        return U_red


    def _reduce_newton_schulz(self, new_cov: Tensor, num_iter: int = 5) -> Tensor:
        """
        Newton-Schulz-based covariance factor reduction.

        1. Form G = new_cov^T new_cov (k x k).
        2. Use Newton-Schulz to approximate G^{-1/2} and obtain an orthonormal basis Q
        spanning the same column space as new_cov.
        3. Eigen-decompose G to get eigenvalues lambda_i and eigenvectors V.
        4. Build U = Q V_r lambda_r^{1/2} so that U U^T = new_cov new_cov^T.
        """
        R = new_cov
        # Gram matrix (k x k)
        G = R.T @ R                                       # (k, k)
        k = G.shape[0]
        I = torch.eye(k, device=R.device, dtype=R.dtype)

        # Frobenius scaling for conditioning
        normG = G.norm(p='fro')
        if normG <= 0:
            print("Warning: Non-positive norm in Newton-Schulz reduction, falling back to QR.")
            return self._reduce_qr(R)
        if not torch.isfinite(normG):
            print("Warning: Non-finite norm in Newton-Schulz reduction, falling back to QR.")
            # Degenerate / bad case: fall back to QR-based factor
            return self._reduce_qr(R)

        A = G / normG
        Y = A.clone()
        Z = I.clone()

        # Newton-Schulz iterations for inverse square root
        for _ in range(num_iter):
            T = 0.5 * (3.0 * I - Z @ Y)
            Y = Y @ T
            Z = T @ Z

        G_inv_sqrt = Z / normG.sqrt()                    # = G^{-1/2}

        # Orthonormal basis spanning col(R)
        Q = R @ G_inv_sqrt                               # (d, k), approx orthonormal

        # Now get eigenvalues of G for scaling (small k x k problem)
        eigvals, eigvecs = torch.linalg.eigh(G)          # ascending
        idx = torch.argsort(eigvals, descending=True)
        eigvals = eigvals[idx]
        eigvecs = eigvecs[:, idx]                        # (k, k)

        r_keep = min(self.r_max, eigvals.shape[0])
        eigvals_r = eigvals[:r_keep].clamp_min(0.0)
        V_r = eigvecs[:, :r_keep]                        # (k, r_keep)

        # Eigenvectors in original space
        Q_sub = Q @ V_r                                  # (d, r_keep)

        # Covariance factor: U U^T = R R^T
        U_red = Q_sub * eigvals_r.sqrt().unsqueeze(0)

        return U_red


    def __str__(self):
        #TODO: update name to 'LowRankEstimator'
        return 'RankOneEstimator' 


    def update(self, g: torch.Tensor, idx: torch.Tensor, update_all: bool = False):
        """
        Rank-one update with bounded memory.
        - Stores U in self.storage_dtype (fp16 on CUDA by default).
        - Performs matmuls in float32 for stability when needed.
        - When the column count exceeds r_max (proxy for rank > r_max),
        reduces U on CPU with QR and copies back to device in storage dtype.
        Returns: flops cost

        TODO: 
            - Consider using torch.linalg.eigh instead, as PSD holds and it is cheaper. 
            - 
        """
        # TODO: Mixed Precision caues fucky behaviour so I skip for now.
        #with torch.autocast(device_type="cuda", enabled=False):
        with torch.no_grad():
            flops = 0
            online_covariance_rank:int = self.cov.shape[1]
            active_size = idx.numel()  # Number of active parameters
            
            # Compute effective rank to prevent singular Gram matrices
            # When active_size < online_covariance_rank, U_block^T @ U_block is singular
            # Limit columns to min(rank, active_size, max_rank_per_update)
            if self.max_rank_per_update is None:
                r_eff = min(online_covariance_rank, active_size)
            else:
                r_eff = min(online_covariance_rank, active_size, self.max_rank_per_update)
            
            U_block:Tensor = self.cov[idx, :r_eff]
            active_gradient:Tensor = g.float()
            
            # Zero gradient detection
            # If gradient is essentially zero, skip covariance update but still update D
            if self.zero_grad_tol > 0:
                g_abs_max = active_gradient.abs().max()
                if g_abs_max <= self.zero_grad_tol:
                    # Gradient is effectively zero - update D with zero residual and early return
                    if self.diagonalise_on_residual:
                        beta = 0.99
                        self.D[idx] = beta * self.D[idx] + (1.0 - beta) * (active_gradient ** 2)
                        self.D[idx] = self.D[idx].clamp(min=self.D_min, max=self.D_max)
                    logger.debug(f"Zero gradient detected (max={g_abs_max:.2e}), skipping cov update")
                    return active_size * 2  # Minimal flops for the check

            if self.momentum is not None:
                m_idx = self.mean[idx]
                active_gradient = active_gradient - m_idx  # Use old mean
                # active_gradient - m_idx: active_size subtractions
                flops += active_size
                self.mean[idx] = self.momentum * m_idx + (1.0 - self.momentum) * active_gradient
                # self.momentum * m_idx, (1-momentum) * active_gradient, sum: 3 * active_size
                flops += 3 * active_size
            
            # Constant gradient detection
            # Check if gradient is constant/near-constant and already captured by existing direction
            skip_new_column = False
            g_mean = active_gradient.mean()
            g_std = active_gradient.std()
            flops += 2 * active_size  # mean and std computation
            
            is_constant_gradient = (g_std <= self.constant_grad_rel_tol * (g_mean.abs() + EPS))
            
            if is_constant_gradient and online_covariance_rank > 0:
                # Gradient is nearly constant - check correlation with most recent column
                last_col = self.cov[idx, -1]
                numerator = torch.dot(last_col, active_gradient)
                denom = last_col.norm() * active_gradient.norm() + EPS
                corr = numerator / denom
                flops += 4 * active_size + 1  # dot product, two norms, division
                
                if corr >= self.constant_grad_corr_tol:
                    # High correlation with existing direction - skip adding new column
                    skip_new_column = True
                    logger.debug(f"Constant gradient detected (std/mean={g_std/(g_mean.abs()+EPS):.2e}, "
                                f"corr={corr:.4f}), skipping new column")

            if r_eff == 0: # No cols, rank=0, first run.
                residual:Tensor = active_gradient
            else: # Gram Schmidt 
                if self.do_gram_schmidt:
                    # U_block: (|idx|, r_eff), active_gradient: (|idx|,)
                    G = U_block.T @ U_block                      # (r_eff, r_eff)
                    # G = U^T U: = 2 * active_size * r_eff^2
                    flops += 2 * active_size * (r_eff ** 2)
                    G = G + EPS * torch.eye(G.shape[0], device=G.device, dtype=G.dtype)
                    # Add EPS * I on diagonal: r_eff adds
                    flops += r_eff
                    b = U_block.T @ active_gradient              # (r_eff,)
                    # U^T g: = 2 * active_size * r_eff
                    flops += 2 * active_size * r_eff
                    
                    # Sanity check: ensure G and b are finite before solve
                    _check_finite(G, "Gram matrix G in LowRankEstimator.update")
                    _check_finite(b, "vector b in LowRankEstimator.update")
                    
                    alpha = torch.linalg.solve(G, b.unsqueeze(1)).squeeze(1)  # (r_eff,)
                    flops += r_eff ** 3  # r_eff x r_eff solve
                    proj = U_block @ alpha                       # (|idx|,)
                    # U alpha: = 2 * active_size * r_eff
                    flops += 2 * active_size * r_eff
                    residual: Tensor = active_gradient - proj
                    # residual = g - proj: active_size subs
                    flops += active_size
                else:
                    # This is only the true orthonormal projection IFF U_block is orthonormal, which it isn not always.
                    residual:Tensor = active_gradient - (U_block @ (U_block.T @ active_gradient))
                    # U_block.T @ active_gradient: 2 * active_size * r_eff
                    # U_block @ (...): 2 * active_size * r_eff
                    # subtraction: active_size
                    flops += 4 * active_size * r_eff + active_size
            
            raw_residual = residual.clone()

            if self.diagonalise_on_residual:
                beta = 0.99
                # raw_residual ** 2: active_size
                # beta * self.D[idx]: active_size
                # (1-beta) * (...): active_size
                # sum: active_size
                flops += 4 * active_size
                self.D[idx] = beta * self.D[idx] + (1.0 - beta) * (raw_residual ** 2)
                # Clamp D to [D_min, D_max] after update
                self.D[idx] = self.D[idx].clamp(min=self.D_min, max=self.D_max)
            else:
                raise NotImplementedError("Only diagonalise_on_residual=True is implemented.")

            # Compute norms for residual test
            res_norm = residual.norm()
            g_norm = active_gradient.norm()
            # residual.norm() + active_gradient.norm(): 2 * (square + sum + sqrt) = 4 * active_size
            flops += 4 * active_size

            # Relative residual test - skip adding new column if residual is negligible
            # This prevents adding nearly duplicate directions and conditioning problems
            if (res_norm <= self.residual_abs_tol or 
                res_norm <= self.residual_rel_tol * (g_norm + EPS)):
                # Residual is negligible so covariance already captures this direction
                return flops
            
            # Skip adding new column if constant gradient was detected with high correlation
            if skip_new_column:
                return flops
            
            if self.normalise:
                residual: Tensor = residual / res_norm
                # Normalisation: one division per element
                flops += active_size

            new_col = torch.zeros(self.total, 1, dtype=self.dtype, device=self.device)
            new_col[idx, 0] = residual
            new_cov:Tensor = torch.cat([self.cov, new_col], dim=1)
            
            if online_covariance_rank >= self.r_max:
                U_red: Tensor = self._reduce_covariance(new_cov)
            else:
                U_red:Tensor = new_cov

            self.cov:Tensor = U_red.to(self.device, dtype=self.dtype)

            current_rank = online_covariance_rank  # Rank before adding new column
            
            if online_covariance_rank >= self.r_max:
                # Reduction when matrix needs compression
                # NOTE: The reduction cost should be based on the active set size, 
                # not the total parameter count, because we only update rows coresponding to active parameters
                new_rank = current_rank + 1
                
                if self.update_method == "svd":
                    # SVD cost: O(active_size * k^2) where k=new_rank  
                    flops += active_size * new_rank**2
                elif self.update_method == "qr":
                    # QR cost: O(active_size * k^2) where k=new_rank
                    flops += active_size * new_rank**2  
                elif self.update_method == "ns":
                    # Newton-Schulz: Gram matrix (k x k) operations + iterations
                    # Gram computation: O(k^2 * active_size), iterations: O(k^3) per iteration
                    num_iter = 5  # From the method
                    flops += new_rank**2 * active_size + num_iter * new_rank**3
                else:
                    raise ValueError(f"Unknown update_method: {self.update_method}")
            
            if self.momentum is not None:
                flops += 0  # for momentum update operations
        return flops


    def get_parameter_variances(self) -> torch.Tensor:
        """
        Calculate parameter variances based on the current covariance estimation.
        For LowRankEstimator, the covariance matrix is approximated as:
        C = U @ U.T + D * I
        The diagoal (variances) are: diag(U @ U.T) + D
        Returns:
            torch.Tensor: Variances for each parameter, shape (total,)
        """
        with torch.no_grad():
            if self.cov.shape[1] == 0:
                # No covariance data yet, return diagonal only
                return self.D.clone()

            # Compute diagonal of U @ U.T
            # For efficiency: diag(U @ U.T) = sum(U * U, dim=1)
            uu_diagonal = torch.sum(self.cov * self.cov, dim=1)

            # Total variance = diagonal from low-rank part + diagonal part
            variances = uu_diagonal + self.D
            
            return variances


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

        if self.momentum is not None and self.mean is not None:
            mean_A = self.mean[A].float()
            mean_T_vec = self.mean[T].to(self.device, dtype=g_A.dtype)
            g_centered = g_A.float() - mean_A
        else:
            mean_T_vec = None
            g_centered = g_A.float()

        # Rank-one Sherman-Morrison with fp32 compute
        d_inv:Tensor = 1.0 / (self.D[A] + 1e-8)                        # (|A|)
        cov_A:Tensor  = self.cov[A, :rank].float()                     # (|A|, rank)
        cov_S:Tensor  = self.cov[T, :rank].float()                     # (|T|, rank)
        z:Tensor    = d_inv * g_centered                               # (|A|,)

        W:Tensor = d_inv.unsqueeze(1) * cov_A                          # (|A|, rank)
        M:Tensor = torch.eye(rank, device=self.device) + cov_A.T @ W   # (rank, rank)
        b:Tensor = cov_A.T @ z                                         # (rank,)
        
        # Sanity check: ensure M and b are finite before solve
        _check_finite(M, "matrix M in LowRankEstimator.estimate")
        _check_finite(b, "vector b in LowRankEstimator.estimate")
        
        y:Tensor = torch.linalg.solve(M, b.unsqueeze(1)).squeeze(1)    # (rank,)

        mean_T_cond:Tensor = (cov_S @ y).to(g_A.dtype)                 # conditional correction

        # add the EMA mean back if present
        if mean_T_vec is not None:
            mean_T: Tensor = mean_T_vec + mean_T_cond
        else:
            mean_T: Tensor = mean_T_cond

        m_A = A.numel()
        m_T = T.numel()
        
        flops_cost = (
                        m_A +                           # d_inv computation
                        m_A +                           # z computation
                        m_A * rank +                    # W computation
                        rank * m_A + rank**2 +          # M computation
                        rank * m_A +                    # b computation  
                        rank**3 +                       # Linear solve
                        rank * m_T                      # Final estimate
                    )
        
        if self.momentum is not None:
            flops_cost += m_A + m_T  # Mean operations for both A and T sets

        return mean_T, flops_cost



class ZeroEstimator(Estimator):
    def __init__(self, total: int, device: Optional[torch.device] = None):
        super().__init__(total, device)
        self.total = total
        self.device = device or torch.device('cpu')
    
    def __str__(self):return 'ZeroEstimator'
    
    def update(self, gradient: Tensor, indexes_to_apply: Tensor, update_all: bool = False) -> int:
        return 0  # No flops used
    
    def estimate(self, A: Tensor, T: Tensor, g_A: Tensor, count: int):
        return torch.zeros(T.numel(), device=self.device, dtype=g_A.dtype), 0  # No flops used
    
    def get_parameter_variances(self):
        return None



class CatOptimiser(Optimizer):
    def __init__(
                self, 
                params: list[nn.Parameter],
                lr: float, 
                At: float,
                estimator_type:Estimator,
                selector: Selector,
                lr_adaption_method:str,
                warmup_steps: int = 0, 
                estimator_kwargs: dict = {},
                **kwargs
                ):
        defaults = dict(lr=lr)
        super().__init__(params, defaults)

        self.lr : float = lr
        self.At_ratio : float = At
        self.selector:Selector = selector
        self.adaptive_lr:str = lr_adaption_method

        self.warmup_steps: torch.tensor = torch.tensor(float(warmup_steps))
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
        self.At_count = max(int(self.At_ratio * self._total_params), 1)           # Size of A set
        self._device = params[0].device if params else torch.device("cpu")
        
        # Move counters to the same device as parameters
        self.warmup_steps = self.warmup_steps.to(self._device)
        self.count = self.count.to(self._device)
        
        # Initialize Adam state variables
        if self.adaptive_lr:
            self.m = torch.zeros(self._total_params, device=self._device)
            self.v = torch.zeros(self._total_params, device=self._device)
        
        self.estimator :Estimator = self._estimator_type(total=self._total_params, device=self._device, **self._estimator_kwargs)
        assert self.At_count > 0, "A_size must be greater than 0."
        self._init_flag = True


    def _select_parameters(self) -> torch.Tensor:
        """
        Select parameter indices based on the configured selector strategy.
        Returns:
            torch.Tensor: Permuted indices of all parameters
        """
        if self.selector == Selector.RANDOM:
            return torch.randperm(self._total_params, device=self._device), 0
        
        elif self.selector == Selector.MIN_VAR:
            if hasattr(self.estimator, "get_parameter_variances"):
                variances = self.estimator.get_parameter_variances()
            else:
                raise NotImplementedError("Estimator does not support variance calculation.")
            sorted_indices = torch.argsort(variances, descending=False)
            # Return sorted indices (lowest variance first), sort_flops = self._total_params * math.log2(self._total_params)
            return sorted_indices, self._total_params * math.log2(self._total_params)

        elif self.selector == Selector.MAX_VAR:
            if hasattr(self.estimator, "get_parameter_variances"):
                variances = self.estimator.get_parameter_variances()
            else:
                raise NotImplementedError("Estimator does not support variance calculation.")
            sorted_indices = torch.argsort(variances, descending=True)
            # Return sorted indices (lowest variance first)
            return sorted_indices, self._total_params * math.log2(self._total_params)
        
        else:
            raise ValueError(f"Unknown selector: {self.selector}")


    @torch.no_grad()
    def step(self, closure=None):
        grads, params, lrs = [], [], []
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is not None:
                    grads.append(p.grad.view(-1))
                    params.append(p)
                    lrs.append(group['lr'])
        if not grads:
            print("Warning: No gradients found in CatOptimiser step.")
            return 0 
        
        # atual work now
        flop_cost = {
                    'selection_cost':0,
                    'estimation_cost':0,
                    'update_cost':0,
                    'lr_adaptation_flops':0,
                    }

        grad_vec = torch.cat(grads)
        if not self._init_flag:
            self._initialize(params)

        in_warmup = (self.warmup_steps > 0) and (self.count < self.warmup_steps)

        if in_warmup:
            flop_cost['update_cost'] += self.estimator.update(
                                                grad_vec, 
                                                torch.arange(self._total_params, device=self._device), 
                                                update_all=True
                                                )
            for g, p, lr in zip(grads, params, lrs):
                p.sub_(lr * g.view_as(p))
            self.count += 1
            return flop_cost

        if not in_warmup:
            if abs(self.count - self.warmup_steps) < EPS:
                # Full Update on WarmedUp Optimsier
                flop_cost['update_cost'] += self.estimator.update(
                                                    grad_vec, 
                                                    torch.arange(self._total_params, device=self._device), 
                                                    update_all=True
                                                    )

            idx, select_cost = self._select_parameters()
            flop_cost['selection_cost'] += select_cost
            ActiveSet, SampledSet = idx[:self.At_count], idx[self.At_count:]

            g_A = grad_vec[ActiveSet]

            flop_cost['update_cost'] += self.estimator.update(g_A, ActiveSet)
            g_T, est_cost = self.estimator.estimate(ActiveSet, SampledSet, g_A, int(self.count.item()))
            flop_cost['estimation_cost'] += est_cost
            g_est = torch.zeros_like(grad_vec)
            g_est[ActiveSet] = g_A
            g_est[SampledSet] = g_T

            if self.adaptive_lr is None:
                offset = 0
                for size, shape, p, lr in zip(self._param_sizes, self._layer_shapes, params, lrs):
                    p_update = g_est[offset:offset + size].view(shape)
                    p.add_(-lr * p_update)
                    offset += size
            
            elif self.adaptive_lr == 'Adam':
                self.beta1 = 0.9
                self.beta2 = 0.95
                m_vec = self.estimator.mean.to(self._device)   #first moment
                v_vec = self.estimator.D.to(self._device)   #second moment (univariate)
                # Bias correction
                step = self.count.item() - self.warmup_steps.item() + 1
                m_hat = m_vec / (1 - self.beta1 ** step)
                v_hat = v_vec / (1 - self.beta2 ** step)
                adaptive_update = m_hat / (torch.sqrt(v_hat) + EPS) # Adam update: p = p - lr * m_hat / (sqrt(v_hat) + eps)
                # Apply updates to parameters
                offset = 0
                for size, shape, p, lr in zip(self._param_sizes, self._layer_shapes, params, lrs):
                    p_update = adaptive_update[offset:offset + size].view(shape)
                    p.add_(-lr * p_update)
                    offset += size 
                flop_cost['lr_adaptation_flops'] = 12 * self._total_params


            elif self.adaptive_lr == 'ConditionalAdam':
                self.beta1 = 0.9
                self.beta2 = 0.95
                # --- ConditionalAdam: use CAT's conditional mean + conditional variance ---

                # We need:
                #   - conditional mean  = g_est   (already built from estimator)
                #   - conditional var   from low-rank + diagonal model: sigma = U U^T + diag(D)
                # For i in ActiveSet (A): g_i is observed, so Var(g_i | g_A) = 0 and
                #   E[g_i^2 | g_A] = g_i^2.
                # For i in SampledSet (T): we use Gaussian conditional covariance:
                #   sigma_T|A = sigma_TT - sigma_TA sigma_AA^{-1} sigma_AT
                # with sigma = U U^T + diag(D). For low-rank + diagonal, one can show:
                #   sigma_T|A = diag(D_T) + U_T (I + U_A^T D_A^{-1} U_A)^{-1} U_T^T
                # Then E[g_i^2 | g_A] = (E[g_i | g_A])^2 + Var(g_i | g_A).

                device = self._device

                # Reuse estimator.mean if available, else fall back to EMA on g_est
                use_estimator_mean = hasattr(self.estimator, "mean") and (self.estimator.mean is not None)

                if use_estimator_mean:
                    m_vec = self.estimator.mean.to(device)
                    # Keep self.m in sync for logging / introspection if it exists
                    if self.m is not None and self.m.shape == m_vec.shape:
                        self.m.copy_(m_vec)
                else:
                    # Fallback: standard Adam-style EMA of the estimated gradient
                    if self.m is None:
                        self.m = torch.zeros_like(g_est, device=device)
                    self.m = self.beta1 * self.m + (1.0 - self.beta1) * g_est
                    m_vec = self.m

                # Conditional variance / second moment:
                # Use estimator.cov (U) and estimator.D (diagonal) if present and rank > 0.
                use_conditional_cov = (
                                        hasattr(self.estimator, "cov")
                                        and hasattr(self.estimator, "D")
                                        and self.estimator.cov is not None
                                        and self.estimator.cov.shape[1] > 0
                                        )

                if use_conditional_cov and SampledSet.numel() > 0:
                    U = self.estimator.cov.to(device)
                    D_full = self.estimator.D.to(device)
                    rank = U.shape[1]

                    # Split low-rank + diagonal pieces on A and T
                    U_A = U[ActiveSet, :rank]         # (|A|, r)
                    U_T = U[SampledSet, :rank]       # (|T|, r)
                    D_A = D_full[ActiveSet]          # (|A|)
                    D_T = D_full[SampledSet]         # (|T|)

                    # Build (I + U_A^T D_A^{-1} U_A)^{-1}
                    d_inv_A = 1.0 / (D_A + 1e-8)     # (|A|)
                    W = d_inv_A.unsqueeze(1) * U_A   # D_A^{-1} U_A  -> (|A|, r)
                    Z = U_A.T @ W                    # U_A^T D_A^{-1} U_A -> (r, r)
                    M = torch.eye(rank, device=device, dtype=U.dtype) + Z
                    
                    # Sanity check: ensure critical tensors are finite before matrix operations
                    _check_finite(M, "matrix M in ConditionalAdam branch")
                    _check_finite(U_T, "matrix U_T in ConditionalAdam branch")
                    _check_finite(D_A, "vector D_A in ConditionalAdam branch")
                    _check_finite(D_T, "vector D_T in ConditionalAdam branch")
                    
                    M_inv = torch.linalg.inv(M)      # (r, r)

                    # Diagonal of U_T M_inv U_T^T: per-coordinate low-rank variance contribution
                    U_T_Minv = U_T @ M_inv           # (|T|, r)
                    diag_lowrank_T = torch.sum(U_T_Minv * U_T, dim=1)  # (|T|,)

                    var_T_cond = D_T + diag_lowrank_T                  # Var(g_T | g_A)

                    # Build per-coordinate conditional second moment
                    cond_second_moment = torch.zeros_like(g_est)

                    # On A: exact gradients, so Var = 0 and E[g^2 | g_A] = g^2
                    cond_second_moment[ActiveSet] = g_est[ActiveSet] * g_est[ActiveSet]

                    # On T: E[g^2 | g_A] = mean^2 + Var
                    cond_second_moment[SampledSet] = (g_est[SampledSet] * g_est[SampledSet] + var_T_cond)
                else:
                    # Fallback: no low-rank info (rank=0 or estimator without cov),
                    # so we just approximate E[g^2] = g_est^2 + diag variance from estimator if available.
                    if hasattr(self.estimator, "get_parameter_variances"):
                        param_variances = self.estimator.get_parameter_variances().to(device)
                    else:
                        param_variances = torch.zeros_like(g_est, device=device)

                    cond_second_moment = g_est * g_est + param_variances

                # Maintain Adam-style EMA for the second moment using the conditional second moment
                if self.v is None:
                    self.v = torch.zeros_like(g_est, device=device)
                self.v = self.beta2 * self.v + (1.0 - self.beta2) * cond_second_moment
                v_vec = self.v

                # Bias correction
                step = self.count.item() - self.warmup_steps.item() + 1
                m_hat = m_vec / (1.0 - self.beta1 ** step)
                v_hat = v_vec / (1.0 - self.beta2 ** step)

                # Conditional Adam update: p = p - lr * m_hat / (sqrt(v_hat) + eps)
                adaptive_update = m_hat / (torch.sqrt(v_hat) + EPS)

                # Apply updates to parameters
                offset = 0
                for size, shape, p, lr in zip(self._param_sizes, self._layer_shapes, params, lrs):
                    p_update = adaptive_update[offset:offset + size].view(shape)
                    p.add_(-lr * p_update)
                    offset += size
                flop_cost['lr_adaptation_flops'] = 5 * self._total_params \
                                                    + ActiveSet.numel() * (1 + 2 * self.estimator.r_max) \
                                                    + SampledSet.numel() * (3 * self.estimator.r_max + 3) \
                                                    + self.estimator.r_max ** 3

            else:
                raise ValueError("Invalid adaptive_lr setting.")

            self.count += 1

            return flop_cost


