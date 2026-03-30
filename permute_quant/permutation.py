import numpy as np
from typing import List


class Permutation:
    """Stores values and their permutation indices."""

    def __init__(self, values: List[float]):
        self.values = np.array(values, dtype=np.float64)
        self.indices = np.arange(len(values), dtype=np.int64)

    def swap_ranges(self, start_a: int, end_a: int, start_b: int, end_b: int):
        """Swap range [start_a, end_a) with range [start_b, end_b)."""
        # Validate ranges
        if (
            start_a < 0
            or end_a > len(self.values)
            or start_b < 0
            or end_b > len(self.values)
        ):
            raise ValueError(
                f"Range out of bounds: [{start_a}, {end_a}), [{start_b}, {end_b}) for length {len(self.values)}"
            )
        if start_a >= end_a or start_b >= end_b:
            raise ValueError(f"Invalid range: start must be < end")
        # Check for overlap
        if not (end_a <= start_b or end_b <= start_a):
            raise ValueError(
                f"Ranges overlap: [{start_a}, {end_a}) and [{start_b}, {end_b})"
            )

        # Extract ranges
        vals_a = self.values[start_a:end_a].copy()
        vals_b = self.values[start_b:end_b].copy()
        idx_a = self.indices[start_a:end_a].copy()
        idx_b = self.indices[start_b:end_b].copy()

        # Determine new layout
        len_a = end_a - start_a
        len_b = end_b - start_b

        # Build new arrays
        new_values = []
        new_indices = []

        # Before first range
        new_values.extend(self.values[:start_a])
        new_indices.extend(self.indices[:start_a])

        # Range b (moved to position a)
        new_values.extend(vals_b)
        new_indices.extend(idx_b)

        # Middle section (between the two ranges)
        if start_b > end_a:
            # Ranges are in order: a, then middle, then b
            new_values.extend(self.values[end_a:start_b])
            new_indices.extend(self.indices[end_a:start_b])
        elif start_a > end_b:
            # Ranges are in order: b, then middle, then a
            new_values.extend(self.values[end_b:start_a])
            new_indices.extend(self.indices[end_b:start_a])
        # If ranges overlap or touch, no middle section

        # Range a (moved to position b)
        new_values.extend(vals_a)
        new_indices.extend(idx_a)

        # After second range
        after_end = max(end_a, end_b)
        new_values.extend(self.values[after_end:])
        new_indices.extend(self.indices[after_end:])

        self.values = np.array(new_values)
        self.indices = np.array(new_indices)

    def get_score(self, group_size: int) -> float:
        """Compute RMSE (root mean squared error) of group sums."""
        n = len(self.values)
        if n == 0:
            raise ValueError("Cannot compute score for empty permutation")
        if n % group_size != 0:
            raise ValueError(f"Length {n} not divisible by group_size {group_size}")

        num_groups = n // group_size
        sums = []
        for i in range(num_groups):
            start = i * group_size
            end = start + group_size
            sums.append(np.sum(self.values[start:end]))

        # Compute RMSE of sums
        sums_array = np.array(sums)
        target = np.mean(sums_array)
        deviations = np.abs(sums_array - target)

        # RMSE: sqrt(mean(deviations^2))
        return float(np.sqrt(np.mean(deviations**2)))

    def write(self, filepath: str):
        """Write permutation indices to file."""
        with open(filepath, "w") as f:
            f.write(" ".join(map(str, self.indices)))

    @classmethod
    def from_blocks(cls, perm: "Permutation", block_size: int) -> "Permutation":
        """Create new permutation where each element is a block sum.

        Args:
            perm: Source permutation with values to aggregate into blocks
            block_size: Number of values per block

        Returns:
            New Permutation with block sums as values
        """
        n = len(perm.values)
        if n % block_size != 0:
            raise ValueError(f"Length {n} not divisible by block_size {block_size}")
        num_blocks = n // block_size
        block_sums = [
            float(np.sum(perm.values[i * block_size : (i + 1) * block_size]))
            for i in range(num_blocks)
        ]
        return cls(block_sums)

    @classmethod
    def compose_block_level(
        cls, fine_perm: "Permutation", coarse_perm: "Permutation", block_size: int
    ) -> "Permutation":
        """Compose fine-grained permutation with coarse block-level permutation.

        Args:
            fine_perm: Level 0 permutation (values and original indices)
            coarse_perm: Level 1 permutation (block sums and block indices)
            block_size: Size of each block in values

        Returns:
            New Permutation with composed indices
        """
        n = len(fine_perm.values)
        result = cls.__new__(cls)
        result.values = np.zeros(n, dtype=np.float64)
        result.indices = np.zeros(n, dtype=np.int64)

        for new_pos, orig_block in enumerate(coarse_perm.indices):
            src_start = int(orig_block) * block_size
            dst_start = new_pos * block_size
            result.values[dst_start : dst_start + block_size] = fine_perm.values[
                src_start : src_start + block_size
            ]
            result.indices[dst_start : dst_start + block_size] = fine_perm.indices[
                src_start : src_start + block_size
            ]

        return result
