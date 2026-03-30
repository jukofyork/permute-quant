"""Apply permutations to GGUF model tensors in-place.

Usage:
    python apply_permutations.py input.gguf perms.txt output.gguf

Permutation file format:
    source_pattern target_pattern1 target_pattern2 ... idx0 idx1 idx2 ...

Example:
    blk\\.0\\.ffn_down\\.(weight|bias) blk\\.0\\.ffn_(up|gate)\\.(weight|bias) 0 53 74 215...
"""

import argparse
import shutil
import sys
from pathlib import Path

from gguf.gguf_reader import GGUFReader

from permute_quant.gguf_permuter import (
    PermutationRegistry,
    apply_permutation_to_tensor,
    get_tensor_data,
    write_tensor_data,
)


def validate_model(reader: GGUFReader) -> None:
    """Check that model only contains supported tensor types."""
    import gguf

    unsupported = []
    for tensor in reader.tensors:
        tensor_type = getattr(tensor, "tensor_type", gguf.GGMLQuantizationType.F32)
        if tensor_type not in (
            gguf.GGMLQuantizationType.F32,
            gguf.GGMLQuantizationType.F16,
            gguf.GGMLQuantizationType.BF16,
        ):
            type_name = gguf.GGMLQuantizationType(tensor_type).name
            unsupported.append(f"{tensor.name}: {type_name}")

    if unsupported:
        raise ValueError(
            f"Only F32, F16, BF16 supported. Found: {', '.join(unsupported[:3])}"
        )


def apply_permutations(input_path: str, perms_file: str, output_path: str) -> None:
    """Copy GGUF file and apply permutations in-place."""
    # Load permutation specifications
    registry = PermutationRegistry.from_file(perms_file)

    # Read model and validate
    reader = GGUFReader(input_path)
    validate_model(reader)

    # Match tensors to permutations
    tensor_map = {t.name: t for t in reader.tensors}
    matches = registry.get_all_matching_tensors(set(tensor_map.keys()))

    if not matches:
        raise ValueError("No tensors matched the permutation patterns")

    # Calculate pattern statistics
    total_patterns = sum(len(match_list) for match_list in matches.values())
    patterns_per_tensor = total_patterns / len(matches) if matches else 0

    # Categorize tensors
    source_tensors = []
    target_tensors = []
    for tensor_name, match_list in matches.items():
        for indices, perm_type, expert_idx in match_list:
            if perm_type == "C":
                source_tensors.append(tensor_name)
            else:
                target_tensors.append(tensor_name)

    # Get unique base names
    def get_base_name(name):
        """Extract base tensor name without block prefix."""
        parts = name.split(".")
        for i, part in enumerate(parts):
            if part.startswith("blk") and i + 2 < len(parts):
                return ".".join(parts[i + 2 :])
        return name

    unique_sources = sorted(set(get_base_name(t) for t in source_tensors))
    unique_targets = sorted(set(get_base_name(t) for t in target_tensors))

    print(
        f"Matched {len(matches)} tensors to {total_patterns} patterns ({patterns_per_tensor:.1f} patterns per tensor)"
    )
    print(
        f"  ├─ {len(source_tensors)} source tensors (columns permuted): {', '.join(unique_sources)}"
    )
    print(
        f"  └─ {len(target_tensors)} target tensors (rows permuted): {', '.join(unique_targets)}"
    )

    # Copy file
    print(f"\nCopying {input_path} to {output_path}...")
    shutil.copy2(input_path, output_path)

    # Apply permutations
    applied = 0
    operation_num = 0
    total_operations = sum(len(match_list) for match_list in matches.values())
    with open(output_path, "r+b") as f:
        for tensor_name, match_list in matches.items():
            tensor = tensor_map[tensor_name]
            data, orig_type = get_tensor_data(tensor)

            # Apply all permutations for this tensor (one per expert for 3D tensors)
            for indices, perm_type, expert_idx in match_list:
                operation_num += 1
                try:
                    data = apply_permutation_to_tensor(
                        data, indices, perm_type, expert_idx
                    )
                    # Map internal codes to display text
                    perm_type_display = {"C": "column", "R": "row"}.get(
                        perm_type, perm_type
                    )
                    if expert_idx >= 0:
                        print(
                            f"[{operation_num}/{total_operations}] Applied {perm_type_display} permutation to {tensor_name} (expert {expert_idx})"
                        )
                    else:
                        print(
                            f"[{operation_num}/{total_operations}] Applied {perm_type_display} permutation to {tensor_name}"
                        )
                except ValueError as e:
                    print(f"Error permuting {tensor_name}: {e}", file=sys.stderr)
                    break
            else:
                # Only write if all permutations succeeded
                write_tensor_data(f, tensor.data_offset, data, orig_type)
                applied += 1

    print(f"Successfully applied {applied} permutation(s)")


def validate_permutations(input_path: str, perms_file: str) -> None:
    """Validate that permutations can be applied to model."""
    registry = PermutationRegistry.from_file(perms_file)
    reader = GGUFReader(input_path)

    tensor_names = {t.name for t in reader.tensors}
    matches = registry.get_all_matching_tensors(tensor_names)

    print(f"Valid: {len(matches)} tensor(s) matched out of {len(tensor_names)} total")


def main():
    parser = argparse.ArgumentParser(description="Apply permutations to GGUF model")
    parser.add_argument("input", help="Input GGUF model file")
    parser.add_argument("perms", help="Permutation file")
    parser.add_argument("output", help="Output GGUF model file")
    parser.add_argument("--validate", action="store_true", help="Validate only")

    args = parser.parse_args()

    if not Path(args.input).exists():
        print(f"Error: Input not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    if not Path(args.perms).exists():
        print(f"Error: Perms file not found: {args.perms}", file=sys.stderr)
        sys.exit(1)

    try:
        if args.validate:
            validate_permutations(args.input, args.perms)
        else:
            apply_permutations(args.input, args.perms, args.output)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
