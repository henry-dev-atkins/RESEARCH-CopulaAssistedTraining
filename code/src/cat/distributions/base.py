"""Common probability-law interface without fitted trajectory state."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class Distribution(ABC):
    """Conditional-law operations owned by an estimator."""

    @abstractmethod
    def conditional_mean(self, estimator: Any, A: Any, n_A: Any, S: Any, n_S: Any, g_A: Any) -> Any:
        """Return the conditional mean over the counted dormant prefix."""

        raise NotImplementedError

    @abstractmethod
    def conditional_variance_diag(
        self,
        estimator: Any,
        A: Any,
        n_A: Any,
        S: Any,
        n_S: Any,
    ) -> Any:
        """Return the conditional covariance diagonal over dormant coordinates."""

        raise NotImplementedError
