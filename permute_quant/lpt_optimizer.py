import heapq
import numpy as np
from permute_quant.base_optimizer import BaseOptimizer
from permute_quant.permutation import Permutation


class LPTOptimizer(BaseOptimizer):
    """Longest Processing Time (LPT) optimizer - greedy assignment."""

    def __init__(self, group_size: int):
        super().__init__(group_size)

    def _optimize_impl(self, perm: Permutation):
        """
        Apply LPT algorithm: assign largest values to smallest groups.
        Ensures each group gets exactly group_size items.
        Modifies perm in-place.
        """
        n = len(perm.values)
        num_groups = n // self.group_size

        if num_groups < 2:
            return

        # Sort by value descending, keep original indices
        items = [(float(perm.values[i]), int(perm.indices[i])) for i in range(n)]
        items.sort(reverse=True, key=lambda x: x[0])

        # Min-heap: (current_sum, group_id)
        # Only add groups that haven't reached capacity
        heap = [(0.0, g) for g in range(num_groups)]
        heapq.heapify(heap)

        groups = [[] for _ in range(num_groups)]

        for value, orig_idx in items:
            current_sum, gid = heapq.heappop(heap)
            groups[gid].append((value, orig_idx))
            new_sum = current_sum + value
            # Only push back if group hasn't reached capacity
            if len(groups[gid]) < self.group_size:
                heapq.heappush(heap, (new_sum, gid))

        # Reconstruct permutation: concatenate groups efficiently
        idx = 0
        for group in groups:
            for value, orig_idx in group:
                perm.values[idx] = value
                perm.indices[idx] = orig_idx
                idx += 1
