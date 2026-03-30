#!/usr/bin/env python3
"""Main entry point for permutation optimization."""

import argparse
import math
import re
import sys
import os
import numpy as np
from typing import List, Dict
from permute_quant.imatrix_reader import read_imatrix, ImatrixData
from permute_quant.permutation import Permutation
from permute_quant.pairwise_optimizer import PairwiseExchangeOptimizer
from permute_quant.lpt_optimizer import LPTOptimizer
from permute_quant.base_optimizer import BaseOptimizer


def normalise_permutation(
    permutation: List[int], block_size: int, super_block_size: int = None
) -> List[int]:
    """Normalize permutation by sorting indices hierarchically.

    Sorts:
    1. Within each block (ascending)
    2. Within each super block (by block's first index)
    3. Super blocks themselves (by first block's first index)

    Returns normalized permutation.
    """
    # First, sort indices within each block
    blocks = []
    for i in range(0, len(permutation), block_size):
        block_indices = permutation[i : i + block_size]
        blocks.append(sorted(block_indices))

    # If super blocks are used, apply hierarchical sorting
    if super_block_size and len(blocks) > 1:
        blocks_per_super = super_block_size // block_size

        # Group blocks into super blocks
        super_blocks = []
        for i in range(0, len(blocks), blocks_per_super):
            super_block = blocks[i : i + blocks_per_super]
            super_blocks.append(super_block)

        # Sort blocks within each super block by their first index
        for super_block in super_blocks:
            super_block.sort(key=lambda b: b[0])

        # Sort super blocks themselves by their first block's first index
        super_blocks.sort(key=lambda sb: sb[0][0])

        # Flatten back to blocks list
        blocks = []
        for super_block in super_blocks:
            blocks.extend(super_block)

    # Flatten all blocks into final permutation
    sorted_perm = []
    for block in blocks:
        sorted_perm.extend(block)

    return sorted_perm


def write_permutation_line(
    f, source_pattern: str, target_pattern: str, expert_idx: int, permutation: List[int]
):
    """Write a permutation line with source pattern, target pattern, expert_idx, and indices."""
    f.write(
        f"{source_pattern} {target_pattern} {expert_idx} "
        + " ".join(map(str, permutation))
        + "\n"
    )
    f.flush()  # Ensure written to disk


def validate_divisible(n: int, divisor: int, name: str):
    """Validate that n is divisible by divisor."""
    if n % divisor != 0:
        raise ValueError(f"Length {n} not divisible by {name} {divisor}")


def apply_optimizer(
    perm: Permutation, opt: BaseOptimizer, key: str, stats: Dict
) -> Permutation:
    """Apply optimizer and record stats."""
    perm, before, after = opt.optimize(perm)
    stats[f"{key}_before"] = before
    stats[f"{key}_after"] = after
    return perm


def apply_optimizer_pair(
    perm: Permutation,
    block_size: int,
    max_iterations: int,
    max_pairs: int,
    prefix: str,
    stats: Dict,
) -> Permutation:
    """Apply LPT + PWR optimizer pair."""
    perm = apply_optimizer(perm, LPTOptimizer(block_size), f"{prefix}_lpt", stats)
    perm = apply_optimizer(
        perm,
        PairwiseExchangeOptimizer(block_size, max_iterations, max_pairs),
        f"{prefix}_pwr",
        stats,
    )
    return perm


def process_tensor(
    name: str,
    values: List[float],
    block_size: int = 32,
    super_block_size: int = None,
    max_iterations: int = 100,
    max_pairs: int = 1000,
) -> Dict:
    """Process one tensor through two-level pipeline."""
    n = len(values)
    stats = {}

    validate_divisible(n, block_size, "block size")

    # Level 0: Values → Blocks (LPT + PWR refinement)
    perm0 = Permutation(values)
    perm0 = apply_optimizer_pair(
        perm0, block_size, max_iterations, max_pairs, "block", stats
    )

    # Level 1: Blocks → Super-blocks
    final_perm = perm0
    if super_block_size and n % super_block_size == 0:
        # Only apply super-block optimization if tensor length is divisible
        validate_divisible(super_block_size, block_size, "block size (super-block)")

        # Create permutation of block sums for level 1 optimization
        perm1 = Permutation.from_blocks(perm0, block_size)
        blocks_per_super = super_block_size // block_size
        num_blocks = len(perm1.values)

        # Skip super-block optimization if there's only 1 super-block
        if num_blocks > blocks_per_super:
            # Optimize arrangement of blocks into super-blocks
            perm1 = apply_optimizer_pair(
                perm1, blocks_per_super, max_iterations, max_pairs, "super", stats
            )
            # Compose: apply level 1's block permutation to level 0's value permutation
            final_perm = Permutation.compose_block_level(perm0, perm1, block_size)

    return {"name": name, "stats": stats, "permutation": final_perm.indices.tolist()}


def pct_reduction(baseline: float, current: float) -> float:
    """Return percentage reduction from baseline (higher is better)."""
    if baseline == 0:
        return 0.0
    return float(100 * (1 - np.float64(current) / np.float64(baseline)))


def _format_step(value: float, baseline: float) -> str:
    """Format value with percentage reduction from baseline (3 sig figs, no scientific notation)."""
    pct = pct_reduction(baseline, value)
    # Calculate decimal places needed for 3 sig figs without scientific notation
    if pct == 0:
        dec_places = 0
    else:
        dec_places = max(0, 2 - int(math.floor(math.log10(abs(pct)))))
    pct_str = f"{pct:.{dec_places}f}"
    # Strip trailing zeros and possible trailing decimal point
    pct_str = pct_str.rstrip("0").rstrip(".")
    return f"{value:.8f} ({pct_str}% reduction)"


def _has_super_block(stats: Dict) -> bool:
    """Check if stats contain super-block optimization results."""
    return "super_lpt_before" in stats


def print_stats_block(name: str, prefix: str, stats: Dict, indent: str = "  "):
    """Print BLOCK or SUPER optimization stats."""
    baseline = stats[f"{prefix}_lpt_before"]
    print(f"{indent}{name}: {baseline:.8f}")
    print(f"{indent}  LPT: {_format_step(stats[f'{prefix}_lpt_after'], baseline)}")
    # PWR reduction is calculated from the original baseline (not LPT output)
    # This shows the cumulative improvement from both optimizers
    print(f"{indent}  PWR: {_format_step(stats[f'{prefix}_pwr_after'], baseline)}")


def print_progress(
    name: str,
    expert_num: int,
    i: int,
    total: int,
    stats: Dict,
    n: int,
    block_size: int,
    super_block_size: int = None,
):
    """Print progress showing BLOCK/SUPER sections with labeled steps."""
    num_blocks = n // block_size
    blocks_info = f"{num_blocks} blocks"

    if super_block_size and n >= super_block_size:
        num_super = n // super_block_size
        info = f"[{blocks_info}, {num_super} super-blocks]"
    else:
        info = f"[{blocks_info}]"

    # Add expert info if applicable
    if expert_num >= 0:
        expert_info = f" (expert {expert_num})"
    else:
        expert_info = ""

    print(f"[{i}/{total}] '{name}'{expert_info} {info}:")
    print_stats_block("BLOCK", "block", stats, indent="  ")
    if _has_super_block(stats):
        print_stats_block("SUPER", "super", stats, indent="  ")
    print()


def print_summary(results: List[Dict]):
    """Print summary statistics."""

    def avg(key, results_subset=None):
        subset = results_subset or results
        return sum(r["stats"][key] for r in subset) / len(subset)

    has_super = any(_has_super_block(r["stats"]) for r in results)

    block_keys = [
        "block_lpt_before",
        "block_lpt_after",
        "block_pwr_before",
        "block_pwr_after",
    ]
    super_keys = [
        "super_lpt_before",
        "super_lpt_after",
        "super_pwr_before",
        "super_pwr_after",
    ]

    # Average block stats across all results
    avg_stats = {k: avg(k) for k in block_keys}

    # Average super stats only across results that have them
    if has_super:
        super_results = [r for r in results if _has_super_block(r["stats"])]
        for k in super_keys:
            avg_stats[k] = avg(k, super_results)

    print("[MEAN]:")
    print_stats_block("BLOCK", "block", avg_stats, indent="  ")
    if has_super:
        print_stats_block("SUPER", "super", avg_stats, indent="  ")


def _positive_int(value):
    iv = int(value)
    if iv <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value}")
    return iv


def main():
    parser = argparse.ArgumentParser(description="Optimize GGUF imatrix permutations")
    parser.add_argument("input", help="Input GGUF or legacy .dat file")
    parser.add_argument("output", help="Output permutations file")
    parser.add_argument("--block-size", type=_positive_int, default=32)
    parser.add_argument("--super-block-size", type=_positive_int, default=None)
    parser.add_argument(
        "--max-iterations",
        type=_positive_int,
        default=100,
        help="Maximum PWR sweeps per level (default: 100)",
    )
    parser.add_argument(
        "--max-pairs",
        type=_positive_int,
        default=1000,
        help="Maximum pairs to check per PWR sweep (default: 1000)",
    )
    args = parser.parse_args()

    imatrix_data = read_imatrix(args.input)
    if not imatrix_data.column_tensors:
        print("No tensors found in input file", file=sys.stderr)
        sys.exit(1)

    # Count tensor types
    def get_tensor_type(name: str) -> str:
        if "_shexp" in name:
            return "shared expert"
        elif "_exps." in name:
            return "expert"
        return "standard"

    type_counts = {"standard": 0, "expert": 0, "shared expert": 0}
    for name, values, expert_idx in imatrix_data.column_tensors:
        ttype = get_tensor_type(name)
        type_counts[ttype] += 1

    print("Options:")
    print(f"  block-size: {args.block_size}")
    print(f"  super-block-size: {args.super_block_size}")
    print(f"  max-iterations: {args.max_iterations}")
    print(f"  max-pairs: {args.max_pairs}")
    print()

    print(f"Processing {len(imatrix_data.column_tensors):,} column tensors:")
    for ttype in ["standard", "expert", "shared expert"]:
        print(f"  {ttype}: {type_counts[ttype]:,}")
    print()

    results = []
    output_file = open(args.output, "w")
    print(f"Writing permutations to '{args.output}'...")

    # Count permutations written
    total_permutations = 0

    try:
        for i, (name, values, expert_idx) in enumerate(imatrix_data.column_tensors, 1):
            try:
                result = process_tensor(
                    name,
                    values,
                    args.block_size,
                    args.super_block_size,
                    args.max_iterations,
                    args.max_pairs,
                )

                print_progress(
                    name,
                    expert_idx,
                    i,
                    len(imatrix_data.column_tensors),
                    result["stats"],
                    len(values),
                    args.block_size,
                    args.super_block_size,
                )
                results.append(result)

                # Compute normalized permutation once
                sorted_perm = normalise_permutation(
                    result["permutation"], args.block_size, args.super_block_size
                )

                # Get regex patterns for this tensor pair
                from permute_quant.tensor_mappings import classify_tensor

                classify_result = classify_tensor(name)

                if classify_result:
                    source_pattern, target_pattern, is_expert = classify_result
                    # Write single line: source_pattern target_pattern expert_idx indices
                    # Use expert_idx from the tuple (already -1 for non-expert, 0-n for expert)
                    write_permutation_line(
                        output_file,
                        source_pattern,
                        target_pattern,
                        expert_idx,
                        sorted_perm,
                    )
                    total_permutations += 1
                else:
                    print(f"Warning: No pattern found for {name}", file=sys.stderr)

            except Exception as e:
                print(f"Error processing {name}: {e}", file=sys.stderr)
                sys.exit(1)
    finally:
        output_file.close()

        # Print summary statistics first
        print_summary(results)

        # Calculate breakdown info
        def get_breakdown_info(type_name: str, count: int) -> str:
            if count == 0:
                return ""

            # Extract block count from first tensor name
            sample_name = None
            for name, _, _ in imatrix_data.column_tensors:
                if get_tensor_type(name) == type_name:
                    sample_name = name
                    break

            if not sample_name:
                return ""

            # Count blocks (unique blk.N prefixes)
            blocks = set()
            experts = set()
            for name, _, expert_idx in imatrix_data.column_tensors:
                if get_tensor_type(name) == type_name:
                    parts = name.split(".")
                    for i, part in enumerate(parts):
                        if part.startswith("blk") and i + 1 < len(parts):
                            blocks.add(parts[i + 1])
                    # Collect expert indices (expert_idx is -1 for non-expert, 0-n for expert)
                    if expert_idx >= 0:
                        experts.add(expert_idx)

            num_blocks = len(blocks)
            num_experts = len(experts) if experts else 1

            if type_name == "standard":
                return f" ({num_blocks} blocks × 1 dense FFN per block)"
            elif type_name == "expert":
                return f" ({num_blocks} blocks × {num_experts} experts per block)"
            else:  # shared expert
                return f" ({num_blocks} blocks × 1 shared expert per block)"

        print(f"\nWrote {total_permutations} permutation patterns to '{args.output}'")
        for ttype in ["standard", "expert", "shared expert"]:
            count = type_counts[ttype]
            breakdown = get_breakdown_info(ttype, count)
            if ttype == "standard":
                prefix = "  ├─"
            elif ttype == "expert":
                prefix = "  ├─"
            else:
                prefix = "  └─"
            print(f"{prefix} {ttype:15} {count:>5,} patterns{breakdown}")


if __name__ == "__main__":
    main()
