import heapq
import numpy as np
from permute_quant.base_optimizer import BaseOptimizer
from permute_quant.permutation import Permutation


class PairwiseExchangeOptimizer(BaseOptimizer):
    """Pairwise exchange (2-opt) optimizer using numpy vectorization with priority queue."""

    def __init__(
        self,
        group_size: int,
        max_iterations: int = 100,
        max_pairs_per_iteration: int = 1000,
    ):
        super().__init__(group_size)
        self.max_iterations = max_iterations
        self.max_pairs_per_iteration = max_pairs_per_iteration

    def _try_swap(self, i, j, values_2d, indices_2d, sums, mean):
        """Try all swaps between groups i and j. Returns (improved, new_i, new_j) or (False, None, None)."""
        si, sj = sums[i], sums[j]
        vi = values_2d[i, :]
        vj = values_2d[j, :]

        # Compute new sums for all combinations
        new_si = si - vi[:, None] + vj[None, :]
        new_sj = sj - vj[None, :] + vi[:, None]

        # The mean does NOT change when swapping between groups (total sum is constant)
        # new_si + new_sj = (si - v_i + v_j) + (sj - v_j + v_i) = si + sj
        # Use variance objective (p=2)
        old_metric = (si - mean) ** 2 + (sj - mean) ** 2
        new_metric = (new_si - mean) ** 2 + (new_sj - mean) ** 2
        delta = old_metric - new_metric

        if delta.max() <= 1e-10:
            return False, None, None

        # Found improvement
        idx = np.unravel_index(np.argmax(delta), delta.shape)
        ii, jj = idx

        # Execute swap
        values_2d[i, ii], values_2d[j, jj] = values_2d[j, jj], values_2d[i, ii]
        indices_2d[i, ii], indices_2d[j, jj] = indices_2d[j, jj], indices_2d[i, ii]

        # Update sums
        sums[i] = new_si[ii, jj]
        sums[j] = new_sj[ii, jj]

        return True, i, j

    def _optimize_impl(self, perm: Permutation):
        """Vectorized 2-opt optimization using priority queue."""
        n = len(perm.values)
        num_groups = n // self.group_size

        if num_groups < 2:
            return

        # Reshape into groups for vectorized operations
        values_2d = perm.values.reshape(num_groups, self.group_size)
        indices_2d = perm.indices.reshape(num_groups, self.group_size)

        # Group sums
        sums = values_2d.sum(axis=1)

        iteration = 0
        total_pairs = num_groups * (num_groups - 1) // 2
        max_pairs = min(self.max_pairs_per_iteration, total_pairs)

        while iteration < self.max_iterations:
            iteration += 1
            swaps_this_iteration = 0

            mean = sums.mean()
            deviations = np.abs(sums - mean)

            # Build priority queue: (-deviation, group_idx)
            # Most deviant groups have highest priority
            pq = [(-deviations[i], i) for i in range(num_groups)]
            heapq.heapify(pq)

            pairs_checked = 0
            checked_pairs = set()

            while pq and pairs_checked < max_pairs:
                # Get the group with largest deviation
                neg_dev, i = heapq.heappop(pq)

                # Skip stale entries (deviation doesn't match current value)
                current_dev = -abs(sums[i] - mean)
                if neg_dev != current_dev:
                    continue

                # Try pairing with other groups, prioritizing opposite side of mean
                # Sort other groups by how much they differ in deviation direction
                other_groups = []
                for j in range(num_groups):
                    if j == i:
                        continue
                    pair_key = (min(i, j), max(i, j))
                    if pair_key in checked_pairs:
                        continue
                    other_groups.append(j)

                # Sort by product of deviations (largest first).
                # Prioritizes pairs where BOTH groups have large deviations,
                # maximizing the search space for profitable swaps.
                # A group with small deviation cannot effectively pair with
                # a highly deviant group - the product captures this synergy.
                si = sums[i]
                other_groups.sort(
                    key=lambda j: abs((sums[j] - mean) * (si - mean)), reverse=True
                )

                for j in other_groups:
                    pair_key = (min(i, j), max(i, j))
                    if pair_key in checked_pairs:
                        continue
                    checked_pairs.add(pair_key)
                    pairs_checked += 1

                    improved, _, _ = self._try_swap(
                        i, j, values_2d, indices_2d, sums, mean
                    )

                    if improved:
                        swaps_this_iteration += 1
                        # Re-add both groups back to priority queue with new deviations
                        # Note: mean doesn't change when swapping between groups (total sum is constant)
                        new_dev_i = abs(sums[i] - mean)
                        new_dev_j = abs(sums[j] - mean)
                        heapq.heappush(pq, (-new_dev_i, i))
                        heapq.heappush(pq, (-new_dev_j, j))

                    if pairs_checked >= max_pairs:
                        break

            # Check convergence criteria - stop if no improvements found
            if swaps_this_iteration == 0:
                break

        # Flatten back
        perm.values[:] = values_2d.reshape(-1)
        perm.indices[:] = indices_2d.reshape(-1)
