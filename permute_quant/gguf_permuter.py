"""Permutation application module for GGUF models.

This module provides clean separation between:
1. Parsing permutation specifications (regex patterns + indices)
2. Matching GGUF tensors to patterns
3. Applying permutations to matched tensors

A permutation matrix P is placed between the output of source tensors
to the input of target tensors.

Format:
    source_pattern target_pattern1 target_pattern2 ... idx0 idx1 idx2 ...

Example:
    blk\\.0\\.ffn_down\\.(weight|bias) blk\\.0\\.ffn_(up|gate)\\.(weight|bias) 0 53 74...

This applies permutation P to:
- Columns of source tensors (ffn_down.weight, ffn_down.bias)
- Rows of target tensors (ffn_up.weight, ffn_up.bias, ffn_gate.weight, ffn_gate.bias)
"""

import re
from typing import Dict, List, Tuple, Optional, Set
import numpy as np
import gguf
from gguf.gguf_reader import GGUFReader
from gguf.quants import quantize


class PermutationSpec:
    """A single permutation specification."""

    def __init__(
        self,
        source_pattern: str,
        target_pattern: str,
        expert_idx: int,
        indices: np.ndarray,
    ):
        """
        Args:
            source_pattern: Regex matching source tensors (columns get permuted)
            target_pattern: Regex matching target tensors (rows get permuted)
            expert_idx: Index of expert (-1 for non-expert tensors, 0-n for expert tensors)
            indices: Permutation array where indices[i] = original index at position i
        """
        self.source_pattern = re.compile(source_pattern)
        self.target_pattern = re.compile(target_pattern)
        self.expert_idx = expert_idx
        self.indices = indices

    def matches_source(self, tensor_name: str) -> bool:
        """Check if tensor name matches source pattern."""
        return bool(self.source_pattern.match(tensor_name))

    def matches_target(self, tensor_name: str) -> bool:
        """Check if tensor name matches target pattern."""
        return bool(self.target_pattern.match(tensor_name))

    def get_permutation_type(self, tensor_name: str) -> Optional[str]:
        """
        Determine if tensor is source (C) or target (R).

        Returns:
            'C' for column permutation (source), 'R' for row permutation (target), None if no match
        """
        if self.matches_source(tensor_name):
            return "C"
        elif self.matches_target(tensor_name):
            return "R"
        return None


class PermutationRegistry:
    """Registry of all permutations from a file."""

    def __init__(self, permutations: List[PermutationSpec]):
        self.permutations = permutations

    @classmethod
    def from_file(cls, filepath: str) -> "PermutationRegistry":
        """Parse permutation file and create registry."""
        permutations = []

        with open(filepath, "r") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue

                parts = line.split()
                if len(parts) < 4:
                    raise ValueError(
                        f"Line {line_num}: need at least 3 fields (source target expert_idx) + indices"
                    )

                # Format: source_pattern target_pattern expert_idx idx0 idx1 idx2 ...
                # First 3 fields are: source_pattern, target_pattern, expert_idx
                source_pattern = parts[0]
                target_pattern = parts[1]
                try:
                    expert_idx = int(parts[2])
                except ValueError:
                    raise ValueError(
                        f"Line {line_num}: expert_idx must be an integer, got '{parts[2]}'"
                    )

                # Remaining fields are indices
                if len(parts) < 4:
                    raise ValueError(
                        f"Line {line_num}: need at least one index after expert_idx"
                    )

                indices = np.array([int(x) for x in parts[3:]], dtype=np.int64)

                permutations.append(
                    PermutationSpec(source_pattern, target_pattern, expert_idx, indices)
                )

        return cls(permutations)

    def get_permutation_for_tensor(
        self, tensor_name: str
    ) -> Optional[Tuple[np.ndarray, str, int]]:
        """
        Get permutation, type, and expert_idx for a tensor.

        Args:
            tensor_name: Name of the tensor

        Returns:
            Tuple of (indices, type, expert_idx) where type is 'C' or 'R',
            expert_idx is -1 for non-expert or 0-n for expert tensors,
            or None if no match
        """
        for perm in self.permutations:
            perm_type = perm.get_permutation_type(tensor_name)
            if perm_type:
                return (perm.indices, perm_type, perm.expert_idx)
        return None

    def get_all_matching_tensors(
        self, available_tensors: Set[str]
    ) -> Dict[str, List[Tuple[np.ndarray, str, int]]]:
        """
        Get all matching tensors from a set of available tensor names.

        Returns:
            Dict mapping tensor_name -> list of (indices, perm_type, expert_idx)
        """
        result = {}
        for tensor_name in available_tensors:
            for perm in self.permutations:
                perm_type = perm.get_permutation_type(tensor_name)
                if perm_type:
                    if tensor_name not in result:
                        result[tensor_name] = []
                    result[tensor_name].append(
                        (perm.indices, perm_type, perm.expert_idx)
                    )
        return result


def _tile_permutation(indices: np.ndarray, target_length: int) -> np.ndarray:
    """Tile permutation to target length.

    Expands a permutation by repeating and offsetting.
    Example: indices=[0,2,1] length=3, target_length=6
             result=[0,1, 4,5, 2,3] (each index i maps to [2*i, 2*i+1])
    """
    if target_length % indices.shape[0] != 0:
        raise ValueError(
            f"Cannot tile permutation of length {indices.shape[0]} to {target_length}"
        )

    tile_factor = target_length // indices.shape[0]
    tiled = np.repeat(indices, tile_factor)
    offsets = np.tile(np.arange(tile_factor), indices.shape[0])
    return tiled * tile_factor + offsets


def apply_permutation_to_tensor(
    data: np.ndarray, indices: np.ndarray, perm_type: str, expert_idx: int = -1
) -> np.ndarray:
    """
    Apply permutation to tensor data.

    For 3D expert tensors (expert_idx >= 0), the tensor has shape
    [num_experts, dim1, dim2]. The permutation is applied
    to the 2D slice corresponding to the specified expert.

    Args:
        data: Tensor data array (2D for regular tensors, 3D for expert tensors)
        indices: Permutation indices
        perm_type: 'C' for columns, 'R' for rows
        expert_idx: Index of expert (-1 for non-expert, 0-n for expert tensors)

    Returns:
        Permuted data (with same shape as input for 2D, or 3D with permuted slice)
    """
    # Handle 3D expert tensors
    if expert_idx >= 0:
        if data.ndim != 3:
            raise ValueError(
                f"Expert tensor must be 3D [num_experts, dim1, dim2], "
                f"got {data.ndim}D with shape {data.shape}"
            )
        if expert_idx >= data.shape[0]:
            raise ValueError(
                f"Expert index {expert_idx} >= num_experts {data.shape[0]}"
            )

        # Extract the 2D slice for this expert: [dim1, dim2]
        expert_slice = data[expert_idx, :, :]

        # Apply permutation to the 2D slice
        if perm_type == "C":
            # Check if permutation needs tiling (e.g., 512 -> 1024 for gate_up)
            if indices.shape[0] != expert_slice.shape[1]:
                if expert_slice.shape[1] % indices.shape[0] == 0:
                    indices = _tile_permutation(indices, expert_slice.shape[1])
                else:
                    raise ValueError(
                        f"Column perm length {indices.shape[0]} != expert slice columns {expert_slice.shape[1]}"
                    )
            permuted_slice = expert_slice[:, indices]
        elif perm_type == "R":
            # Check if permutation needs tiling (e.g., 512 -> 1024 for gate_up)
            if indices.shape[0] != expert_slice.shape[0]:
                if expert_slice.shape[0] % indices.shape[0] == 0:
                    indices = _tile_permutation(indices, expert_slice.shape[0])
                else:
                    raise ValueError(
                        f"Row perm length {indices.shape[0]} != expert slice rows {expert_slice.shape[0]}"
                    )
            permuted_slice = expert_slice[indices]
        else:
            raise ValueError(f"Invalid permutation type: {perm_type}")

        # Put the permuted slice back into the 3D tensor
        result = data.copy()
        result[expert_idx, :, :] = permuted_slice
        return result

    # Handle regular 2D tensors (non-expert)
    if data.ndim != 2:
        raise ValueError(
            f"Non-expert tensor must be 2D, got {data.ndim}D with shape {data.shape}. "
            f"Use expert_idx >= 0 for 3D expert tensors."
        )

    if perm_type == "C":
        if indices.shape[0] != data.shape[1]:
            raise ValueError(
                f"Column perm length {indices.shape[0]} != tensor columns {data.shape[1]}"
            )
        return data[:, indices]
    elif perm_type == "R":
        if indices.shape[0] != data.shape[0]:
            raise ValueError(
                f"Row perm length {indices.shape[0]} != tensor rows {data.shape[0]}"
            )
        return data[indices]
    else:
        raise ValueError(f"Invalid permutation type: {perm_type}")


def get_tensor_data(tensor) -> Tuple[np.ndarray, gguf.GGMLQuantizationType]:
    """Extract tensor data, dequantizing if necessary."""
    orig_type = getattr(tensor, "tensor_type", gguf.GGMLQuantizationType.F32)

    if orig_type == gguf.GGMLQuantizationType.BF16:
        return gguf.dequantize(tensor.data, orig_type), orig_type
    else:
        return np.array(tensor.data), orig_type


def write_tensor_data(
    f, offset: int, data: np.ndarray, tensor_type: gguf.GGMLQuantizationType
) -> None:
    """Write tensor data to file at specific offset."""
    f.seek(offset)

    if tensor_type == gguf.GGMLQuantizationType.BF16:
        data = quantize(data, tensor_type)

    f.write(data.tobytes())
