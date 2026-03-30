from abc import ABC, abstractmethod
from typing import Tuple
from permute_quant.permutation import Permutation


class BaseOptimizer(ABC):
    """Base class for permutation optimizers."""

    def __init__(self, group_size: int):
        """
        Initialize optimizer.

        Args:
            group_size: Size of groups to optimize (e.g., 32 for blocks)
        """
        self.group_size = group_size

    def score(self, perm: Permutation) -> float:
        """Compute RMSE score for a permutation."""
        return perm.get_score(self.group_size)

    def optimize(self, perm: Permutation) -> Tuple[Permutation, float, float]:
        """
        Optimize a permutation.

        Template method that handles the common pattern:
        1. Copy input permutation
        2. Score before
        3. Run subclass-specific optimization
        4. Score after

        Args:
            perm: Permutation to optimize

        Returns:
            Tuple of (optimized_perm, score_before, score_after)
        """
        new_perm = self._copy(perm)
        score_before = self.score(new_perm)
        self._optimize_impl(new_perm)
        score_after = self.score(new_perm)
        return new_perm, score_before, score_after

    def _copy(self, perm: Permutation) -> Permutation:
        """Create a copy of a permutation."""
        new_perm = Permutation(perm.values.tolist())
        new_perm.indices = perm.indices.copy()
        return new_perm

    @abstractmethod
    def _optimize_impl(self, perm: Permutation):
        """
        Subclasses implement actual optimization here.

        Args:
            perm: Permutation to optimize (modified in-place)
        """
        pass
