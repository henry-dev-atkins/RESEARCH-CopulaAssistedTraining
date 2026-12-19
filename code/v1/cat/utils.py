from abc import ABC, abstractmethod
from typing import Optional
from torch import Tensor
import torch


EPS = 1e-6

import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)



def ensure_psd(mat: torch.Tensor, eps: float = EPS, max_iter: int = 5) -> torch.Tensor:
    # Prepro. Maybe not needed, 
    d = mat.shape[0]
    mat = mat.clone()
    mat = torch.where(torch.isfinite(mat), mat, torch.zeros_like(mat))
    mat = 0.5 * (mat + mat.T)
    mat = torch.clamp(mat, -1.0, 1.0)
    I = torch.eye(d, dtype=mat.dtype, device=mat.device)

    jitter_val = eps
    for _ in range(max_iter + 1):
        try:
            L = torch.linalg.cholesky(mat + jitter_val * I)
            if torch.isnan(L).any():
                raise RuntimeError("NaNs in Cholesky")
            return L
        except RuntimeError:
            logger.info(f"[ensure_psd] cholesky failed on attempt {_+1}, "
                        f"increasing jitter from {jitter_val:.1e} to {jitter_val*10:.1e}")
            jitter_val *= 10.0
            
    return torch.linalg.cholesky(mat + jitter_val * I)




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
    def estimator_error(self) -> float:
        pass



def cat_memory(optimiser):
    # Import here to avoid circular dependency
    from cat.CAT import CatOptimiser, LowRankEstimator
    
    if not optimiser._init_flag:
        raise ValueError("Optimiser not initialized, cannot compute memory.")
    estimator: Estimator = optimiser.estimator
    if isinstance(estimator, LowRankEstimator):
        r = estimator.cov.shape[1]
        cat_update_bytes = 4 * optimiser.A_size * r  # U_block and related computations in float32
        cat_state_bytes = estimator.cov.numel() * torch.finfo(estimator.cov.dtype).bits // 8 + estimator.D.numel() * torch.finfo(estimator.D.dtype).bits // 8 + estimator.count.numel() * torch.finfo(estimator.count.dtype).bits // 8
    else:
        raise NotImplementedError(f"Memory computation not implemented for estimator type {type(estimator)}")
    return cat_update_bytes, cat_state_bytes