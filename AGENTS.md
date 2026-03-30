# AGENTS.md - Guidelines for AI Coding Agents

## Build / Lint / Test Commands

```bash
# Lint all Python files (use ruff if available, otherwise flake8)
ruff check *.py

# Run the test script on all imatrix files
bash test_optimizer.sh

# Run optimizer on a single file (for quick testing)
python optimize_permutations.py models/imatrix/Qwen1.5-0.5B-imatrix.gguf output.txt --super-block-size 256

# Test on MoE model (Qwen3.5)
python optimize_permutations.py models/imatrix/Qwen3.5-35B-A3B-fused-exps-imatrix.gguf output.txt

# Validate permutations against model
python apply_permutations.py models/original/Qwen3.5-35B-A3B-fused-exps.gguf perms.txt output.gguf --validate

# No formal unit test framework - test by running on actual data files
```

## Code Style Guidelines

### General
- **Python 3.7+** with type hints throughout
- **Docstrings**: Google style (Args, Returns, Raises)
- **Line length**: ~100 characters (be reasonable)
- **Imports**: Grouped as stdlib, third-party (numpy), local modules

### Naming Conventions
- **Classes**: `PascalCase` (e.g., `BaseOptimizer`, `Permutation`)
- **Functions/variables**: `snake_case` (e.g., `compute_importance`, `block_size`)
- **Constants**: `UPPER_CASE` (e.g., `TENSOR_PAIRS`, `BLOCK_SIZE`)
- **Private**: `_prefix` for internal use (e.g., `_copy`, `_is_gguf_file`)
- **Abstract methods**: Use `@abstractmethod` decorator

### Type Hints
- Always use type hints for function parameters and return types
- Use `from typing import ...` imports (List, Dict, Tuple, Optional, etc.)
- Use numpy types explicitly: `np.ndarray`, `np.float64`, `np.int64`

### Error Handling
- **Fail early, fail hard**: Validate inputs at function boundaries
- Use `ValueError` for invalid arguments/state
- **Never silently skip errors** - no empty except blocks
- Raise immediately with descriptive messages
- Example: `raise ValueError(f"Length {n} not divisible by block_size {block_size}")`

### Code Organization
- One concept per file (e.g., `permutation.py`, `base_optimizer.py`)
- Abstract base classes in separate files
- Utility modules for shared logic (e.g., `tensor_mappings.py`)
- Main entry point: `optimize_permutations.py`

### Performance
- **Vectorized numpy operations** preferred over Python loops
- Use `num_groups = n // group_size` for integer division
- Avoid unnecessary data copying
- Immediate file I/O (write as you go, don't buffer everything)

### Documentation
- Module-level docstrings explain the "why"
- Function docstrings explain the "what" and "how"
- Comments for complex algorithms (especially math-heavy code)
- Keep docstrings concise but complete

### External Dependencies
- **Minimal dependencies**: Only numpy is required
- Don't add new dependencies without strong justification
- This codebase must run in restricted environments

### Input Validation
- Check divisibility: `if n % group_size != 0: raise ValueError(...)`
- Validate file formats by reading magic bytes
- Check array shapes before operations
- Assume validity after initial validation (no redundant checks)

### Git Conventions
- No commits unless explicitly requested
- Test changes by running on actual imatrix files
- Ensure ruff passes before considering done

## Project-Specific Patterns

### Permutation Representation
- Permutation indices represent "where original index X should go"
- If `perm[i] = j`, then original[j] goes to position i
- Works for both row and column permutations

### Two-Level Optimization
```python
# Level 0: Values → Blocks (LPT + PWR)
perm0 = Permutation(values)
perm0 = apply_optimizer_pair(perm0, block_size, ...)

# Level 1: Blocks → Super-blocks (optional)
if super_block_size and n % super_block_size == 0:
    perm1 = Permutation.from_blocks(perm0, block_size)
    perm1 = apply_optimizer_pair(perm1, blocks_per_super, ...)
    final_perm = Permutation.compose_block_level(perm0, perm1, block_size)
```

### Tensor Pair Handling
- Column sources (ffn_down, attn_output) are optimized
- Row targets (ffn_up/gate, attn_v) use same permutation
- Handle variants: `mlp`, `shexp` (shared expert), `exps` (MoE experts)
- Fused variant: `ffn_gate_up` (gate before up, for Qwen models)

## GGUF/GGML Tensor Handling

### Critical: Shape vs Data Shape

**For BF16 tensors in GGUF:**
- `tensor.shape`: Logical dimensions from GGUF header (e.g., [512, 2048, 256])
- `tensor.n_elements`: Total logical element count
- `tensor.data.shape`: Physical storage shape in bytes (e.g., (256, 2048, 1024))
- **The last dimension in data.shape is 2× the logical dimension**

**Example (Qwen3.5):**
```python
# ffn_down_exps tensor
logical_shape = [256, 2048, 512]  # [experts, hidden, intermediate]
data_shape = (256, 2048, 1024)     # Physical: last dim is 2× for BF16 bytes

# Always use tensor.shape for logical dimensions
# Only use tensor.data for actual byte manipulation
```

### Expert Tensor Slicing

**3D Expert Tensors** (e.g., ffn_down_exps):
```python
# Correct slicing for expert_idx
data[expert_idx, :, :]  # Returns [hidden, intermediate] 2D slice

# WRONG - this was the bug
data[:, :, expert_idx]  # Returns [experts, hidden] - completely wrong!
```

### Permutation Tiling for Fused Tensors

For **fused gate_up** tensors (1024 rows = 2×512 intermediate features):
```python
# Expand 512-length permutation to 1024
def _tile_permutation(indices, target_length):
    tile_factor = target_length // len(indices)  # 2 for gate_up
    tiled = np.repeat(indices, tile_factor)
    offsets = np.tile(np.arange(tile_factor), len(indices))
    return tiled * tile_factor + offsets

# Example: [0, 2, 1, 3] (length 4) → [0, 1, 4, 5, 2, 3, 6, 7] (length 8)
```

### Type Handling

**Supported tensor types:** F32, F16, BF16 only
- **BF16**: Dequantize to F32 for processing, re-quantize when writing
- **F16/F32**: Process natively without conversion
- **Quantized types** (Q4_0, Q8_0, etc.): Reject with clear error

```python
# In get_tensor_data()
if orig_type == gguf.GGMLQuantizationType.BF16:
    return gguf.dequantize(tensor.data, orig_type), orig_type
else:
    return np.array(tensor.data), orig_type  # F16, F32 handled natively

# In write_tensor_data()
if tensor_type == gguf.GGMLQuantizationType.BF16:
    data = quantize(data, tensor_type)  # Cast back to BF16
```

## GGUF-Py Library Location

The gguf-py library is vendored in `docs/gguf-py/` for compatibility:
```python
# Import from vendored location
from gguf.gguf_reader import GGUFReader
import gguf  # Constants and utilities
```

**Key functions:**
- `GGUFReader(path)` - Read GGUF files
- `gguf.GGMLQuantizationType` - Enum of all quantization types
- `gguf.dequantize(data, qtype)` - Convert quantized data to float
- `gguf.quantize(data, qtype)` - Convert float to quantized format

## Testing Approach
- No pytest/unittest - test by running on real .dat and .gguf files
- Test files in `models/imatrix/` and `models/original/` directories
- Compare outputs between runs for regression testing
- Check both legacy .dat format and GGUF format
- **Always test on MoE models** (Qwen3.5) after changes

## ⚠️ CRITICAL WARNING: DO NOT READ PERMUTATION OUTPUT FILES

**The `*_perms.txt` files are HUGE (1-2MB each, hundreds of thousands of integers). Reading them wastes massive amounts of context.**

### How to check output files safely:

```bash
# View just the first few lines (tensor names and first few indices)
head -5 imatrix_files/Qwen1.5-0.5B-imatrix.gguf_perms.txt

# Check if a specific tensor exists in output
grep "attn_q" imatrix_files/Qwen1.5-0.5B-imatrix.gguf_perms.txt | head -1

# Get just the tensor names (first column)
cut -d' ' -f1 imatrix_files/Qwen1.5-0.5B-imatrix.gguf_perms.txt | head -20

# Count lines
wc -l imatrix_files/Qwen1.5-0.5B-imatrix.gguf_perms.txt

# View specific line range (e.g., lines 5-10)
sed -n '5,10p' imatrix_files/Qwen1.5-0.5B-imatrix.gguf_perms.txt
```

### Why this matters:
- A typical output file has ~50,000+ integers
- Reading the full file can consume 25%+ of your context window
- Always use `head`, `cut`, `grep`, `sed`, or `awk` to view partial content
- If you need to analyze the full file, use bash tools, not the Read tool

## Common Pitfalls

### 1. Confusing Logical vs Physical Shapes
- **Logical shape** = What the tensor represents (from tensor.shape)
- **Physical shape** = How it's stored in memory (from tensor.data.shape)
- For BF16: physical last dimension = 2 × logical last dimension

### 2. Expert Tensor Dimension Order
- Imatrix expert tensors: [num_experts, features] (e.g., 256×512)
- NOT [features, num_experts] as you might expect from PyTorch conventions
- Always check actual shape before assuming!

### 3. GGUF Dimension Storage Order
- GGUF stores dimensions in reverse order from numpy
- tensor.shape = [dim2, dim1, dim0] (GGUF order)
- tensor.data.shape after reversal = (dim0, dim1, dim2) (numpy order)
- Usually [num_experts, hidden, intermediate] for expert tensors

### 4. Fused Gate_Up Tensors
- Qwen3.5 uses fused gate+up: 1024 = 2×512 intermediate features
- Permutation of length 512 must be tiled to 1024
- Each index i maps to positions [2*i, 2*i+1]

## Debugging Tips

### Verify Tensor Shapes
```bash
python3 << 'EOF'
from gguf.gguf_reader import GGUFReader
reader = GGUFReader('models/original/Qwen3.5-35B-A3B-fused-exps.gguf')
for t in reader.tensors:
    if 'ffn_down_exps' in t.name:
        print(f"{t.name}:")
        print(f"  tensor.shape: {t.shape}")
        print(f"  tensor.data.shape: {t.data.shape}")
        print(f"  dtype: {t.data.dtype}")
EOF
```

### Check Imatrix Data
```bash
python3 << 'EOF'
from gguf.gguf_reader import GGUFReader
reader = GGUFReader('models/imatrix/Qwen3.5-35B-A3B-fused-exps-imatrix.gguf')
for t in reader.tensors:
    if 'ffn_down_exps' in t.name and 'blk.0' in t.name:
        print(f"{t.name}: {t.data.shape}")
EOF
```

### Validate Permutations
```bash
python apply_permutations.py model.gguf perms.txt output.gguf --validate
```
