***EDIT (30/11/26):***

Found the following 3 papers that already explore this idea, so linking here in case I ever come back to this:

[DuQuant: Distributing Outliers via Dual Transformation Makes Stronger Quantized LLMs](https://arxiv.org/abs/2406.01721v2)

[DuQuant++: Fine-grained Rotation Enhances Microscaling FP4 Quantization](https://arxiv.org/abs/2604.17789v2)

[PermuQuant: Lowering Per-Group Quantization Error by Reordering Channels for Diffusion Models](https://arxiv.org/abs/2605.09503)

Also found this paper from 2019 that isn't about permutations, but duplication of `up/gate/down` triplets and very easy to test in llama.cpp in future:

[Improving Neural Network Quantization without Retraining using Outlier Channel Splitting](https://arxiv.org/abs/1901.09504)

---

# GGUF Importance Matrix Permutation Optimizer

Optimizes the ordering of MLP (Multi-Layer Perceptron) weights in transformer models to minimize variance within quantization blocks. This leads to better quantized model quality when using llama.cpp's imatrix-based quantization.

**Now with full support for MoE (Mixture of Experts) models including Qwen3.5!**

## Overview

When quantizing neural networks, weights are grouped into blocks (typically 32 values) and quantized together. The variance within each block directly impacts quantization error - blocks with similar total "importance" quantize better than blocks with wildly different sums.

This tool reorders the weight importance values so that each quantization block has a balanced total importance, minimizing quantization error.

## Installation

No installation required. Just ensure you have Python 3.7+ with numpy:

```bash
pip install numpy
```

## Usage

### Basic Usage - Generate Permutations

```bash
python optimize_permutations.py <input_imatrix> <output_perms>
```

Example:
```bash
python optimize_permutations.py model.imatrix.gguf model.perms.txt
```

### With Super-Block Optimization

For better results on large tensors, use two-level optimization:

```bash
python optimize_permutations.py model.imatrix.gguf model.perms.txt --super-block-size 256
```

### Apply Permutations to Model

After generating permutations, apply them to the actual GGUF model:

```bash
python apply_permutations.py input.gguf perms.txt output.gguf
```

Validate without modifying:
```bash
python apply_permutations.py input.gguf perms.txt output.gguf --validate
```

### Command Line Options (optimize_permutations.py)

```
positional arguments:
  input                 Input GGUF or legacy .dat file
  output                Output permutations file

optional arguments:
  -h, --help            Show help message
  --block-size BLOCK_SIZE
                        Size of quantization blocks (default: 32)
  --super-block-size SUPER_BLOCK_SIZE
                        Size of super-blocks for hierarchical optimization
  --max-iterations MAX_ITERATIONS
                        Maximum PWR refinement sweeps (default: 100)
  --max-pairs MAX_PAIRS
                        Maximum pairs to check per sweep (default: 1000)
```

## Supported Models

### Dense Models
- Qwen 1.5, 2.5 series
- Llama, Mistral, and other standard transformers

### MoE (Mixture of Experts) Models
- **Qwen3** - Unfused experts (separate gate/up tensors)
- **Qwen3.5** - Fused gate_up experts (combined gate+up projection)

The optimizer automatically detects expert tensors and handles the dimension mapping between source (ffn_down) and target (ffn_gate_up) tensors.

## The Mathematics

### Problem Statement

Given a list of importance values `v[0], v[1], ..., v[n-1]`, we want to find a permutation `p` such that when we group the permuted values into blocks of size `B`:

```
Block 0: v[p[0]], v[p[1]], ..., v[p[B-1]]
Block 1: v[p[B]], v[p[B+1]], ..., v[p[2B-1]]
...
```

The variance of block sums is minimized:

```
Minimize: Var(S) where S[i] = sum of values in block i
```

### Why This Matters for Quantization

Quantization maps continuous values to discrete levels. When a block has high variance (some very large, some very small values), the quantization range must be large to accommodate extremes, losing precision on smaller values.

By balancing block sums:
- All blocks have similar magnitude
- Quantization ranges can be tighter
- Better overall precision

### Objective Function: RMSE

We use Root Mean Square Error (RMSE) to measure variance:

```
RMSE = sqrt(mean((S[i] - mean(S))^2))
```

Where:
- `S[i]` = sum of values in block `i`
- `mean(S)` = average block sum (constant for given permutation)
- Lower RMSE = more balanced blocks

## Algorithms

### Level 0: Values → Blocks

Two-phase optimization within each tensor:

#### Phase 1: LPT (Longest Processing Time)

A greedy algorithm that assigns the largest remaining value to the group with the smallest current sum.

**Algorithm:**
```
1. Sort all values in descending order
2. Initialize empty groups (blocks)
3. For each value (largest first):
   a. Find the group with minimum current sum
   b. Assign value to that group
4. Result: Balanced initial assignment
```

**Why it works:** Always putting large values in the emptiest groups prevents any single group from becoming too heavy.

**Complexity:** O(n log n) - dominated by sorting

#### Phase 2: PWR (Pairwise Refinement)

A local search that swaps values between blocks to further reduce variance.

**Algorithm:**
```
1. Reshape values into 2D array (blocks × block_size)
2. While improvements found:
   a. Build priority queue of blocks by deviation from mean
   b. For most deviant blocks, try swapping with other blocks
   c. If swap reduces variance, keep it
   d. Re-add modified blocks to queue
3. Stop when no improvements found or max iterations reached
```

**Key Optimizations:**
- **Priority Queue:** Most deviant blocks checked first
- **Product Heuristic:** Sorts candidate pairs by `abs((dev_i) * (dev_j))` - prioritizes pairs where BOTH blocks have large deviations
- **Lazy Deletion:** Skips stale priority queue entries
- **Vectorized Operations:** Uses NumPy for fast swap evaluation

**Why it works:** Local search finds refinements that greedy assignment missed.

**Complexity:** O(iterations × pairs × block_size²) - but vectorized and pruned

### Level 1: Blocks → Super-Blocks (Optional)

For very large tensors, we add a second optimization level:

1. **Aggregate blocks:** Compute sum of each block from Level 0
2. **Optimize super-blocks:** Apply LPT+PWR to arrange blocks into super-blocks
3. **Compose:** Apply super-block permutation to Level 0's block arrangement

**Benefit:** Captures larger-scale structure that single-level optimization misses.

**Example:**
- Tensor: 17,408 values
- Block size: 32 → 544 blocks
- Super-block size: 256 (8 blocks) → 68 super-blocks

## Output Format

The output file contains one line per source tensor:

```
<source_pattern> <target_pattern> <expert_idx> <index_0> <index_1> ... <index_n-1>
```

Where:
- `source_pattern` - Regex matching source tensors (columns get permuted)
- `target_pattern` - Regex matching target tensors (rows get permuted)
- `expert_idx` - Expert index (-1 for non-expert, 0-n for expert tensors)
- `index_i` - The original position that should go to position `i`

### Example Output

```
blk\.0\.ffn_down\.(weight|bias) blk\.0\.ffn_(up|gate)\.(weight|bias) -1 0 5 12 18 23 31 45 ...
blk\.0\.ffn_down_exps\.(weight|bias) blk\.0\.ffn_gate_up_exps\.(weight|bias) 0 58 78 151 167 180 ...
blk\.0\.ffn_down_exps\.(weight|bias) blk\.0\.ffn_gate_up_exps\.(weight|bias) 1 31 58 148 182 204 ...
```

### Hierarchical Sorting

For human readability, indices are sorted hierarchically:

1. **Within each block:** Indices sorted ascending
2. **Within each super-block:** Blocks sorted by first index  
3. **Super-blocks themselves:** Sorted by first block's first index

This ensures:
- Deterministic output (same optimization → same output)
- Human-readable diffs
- No effect on optimization quality (order within blocks doesn't change sums)

## Implementation Details

### Architecture

```
optimize_permutations.py (main entry)
├── permute_quant/
│   ├── imatrix_reader.py     # Read GGUF/.dat imatrix files
│   ├── tensor_mappings.py    # Tensor relationship definitions
│   ├── gguf_permuter.py      # Permutation application logic
│   ├── permutation.py        # Permutation data structure
│   ├── base_optimizer.py     # Base optimizer class
│   ├── lpt_optimizer.py      # LPT implementation
│   └── pairwise_optimizer.py # PWR implementation
└── apply_permutations.py     # Apply permutations to GGUF models
```

### Key Design Decisions

1. **Fixed p=2 (variance):** Removed p-norm flexibility after testing showed variance minimization works best for quantization

2. **Two-level hierarchy:** Super-block optimization adds ~10-20% improvement on large tensors with minimal overhead

3. **Product-based sorting:** The heuristic `abs((s_j - mean) * (s_i - mean))` works better than deviation-only sorting because it prioritizes "high-energy" pairs where both blocks have room to improve

4. **Immediate file writing:** Permutations written as processed to handle large files and allow progress monitoring

5. **MoE Support:** Expert tensors handled specially with dimension tiling (e.g., 512→1024 expansion for fused gate_up tensors)

## MoE (Expert) Tensor Handling

For MoE models, the permutation must be applied consistently across:
- **Source:** ffn_down_exps (columns permuted)
- **Target:** ffn_gate_up_exps (rows permuted)

The shared dimension (intermediate features, typically 512) is what gets permuted.

For **fused gate_up** tensors (Qwen3.5), the 512-length permutation is expanded to 1024 by duplicating each index pair:
- Index `i` maps to positions `[2*i, 2*i+1]`
- This maintains the relationship between gate and up projections

## Performance

Typical performance on modern CPU:
- Small tensors (~1K values): <1 second
- Medium tensors (~10K values): 5-10 seconds  
- Large tensors (~100K values): 1-2 minutes
- MoE models (10K+ expert tensors): 5-15 minutes

Memory usage: O(n) - stores values and permutation indices

## Validation

The tool includes validation that:
- All tensor sizes are divisible by block size
- All indices are in valid range [0, n-1]
- No duplicate indices in permutation
- Output permutations produce expected RMSE scores
- GGUF tensor types are supported (F32, F16, BF16 only)

## Troubleshooting

**Error: "Length N not divisible by block size 32"**
→ The tensor size isn't compatible with block size. Check the GGUF file or adjust `--block-size`.

**Error: "Only F32, F16, BF16 supported"**
→ The model contains quantized tensors (Q4_0, Q8_0, etc.) that can't be permuted. Use an unquantized (F16/BF16) model.

**Error: "Column perm length 512 != expert slice columns 1024"**
→ This should not happen with the latest version. The permutation tiling should automatically handle this.

**Poor optimization results**
→ Try increasing `--max-iterations` or `--max-pairs`, or use `--super-block-size` for hierarchical optimization.

**Memory errors**
→ The tensor is very large. The tool processes one tensor at a time, but you may need to split the imatrix file.

## References

- llama.cpp imatrix tool: https://github.com/ggerganov/llama.cpp
- GGUF format specification (see docs/gguf.md)
- Longest Processing Time (LPT) scheduling algorithm
- 2-opt local search for combinatorial optimization

## License

Apache 2.0 License - See [LICENSE](LICENSE) for details
