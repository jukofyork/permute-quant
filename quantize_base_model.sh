#!/bin/bash

set -e

if [ $# -ne 2 ]; then
    echo "Usage: $0 <base_name> <quant_type>"
    echo "Example: $0 Qwen1.5-0.5B Q4_0"
    exit 1
fi

BASE_NAME="$1"
QUANT_TYPE="$2"

# Test file
WIKITEXT="data/wiki.test.raw"

# Directories
ORIGINAL_DIR="models/original"
IMATRIX_DIR="models/imatrix"
PERMUTED_DIR="models/permuted"

# Create if doesn't exist
mkdir -p "$PERMUTED_DIR"

# Files
ORIGINAL_FILE="${ORIGINAL_DIR}/${BASE_NAME}.gguf"
IMATRIX_FILE="${IMATRIX_DIR}/${BASE_NAME}-imatrix.gguf"
PERMS_FILE="${PERMUTED_DIR}/${BASE_NAME}.txt"
PERMUTED_FILE="${PERMUTED_DIR}/${BASE_NAME}.gguf"

# Quantized files
QUANTIZED_OUTPUT_FILE="${ORIGINAL_DIR}/${BASE_NAME}-${QUANT_TYPE}.gguf"
QUANTIZED_PERMUTED_FILE="${PERMUTED_DIR}/${BASE_NAME}-${QUANT_TYPE}.gguf"

# Check if original model exists
if [ ! -f "$ORIGINAL_FILE" ]; then
    echo "Error: Original model not found: $ORIGINAL_FILE"
    exit 1
fi

# Check if imatrix file exists
if [ ! -f "$IMATRIX_FILE" ]; then
    echo "Error: Imatrix for model not found: $IMATRIX_FILE"
    exit 1
fi

# Check if original already quantized to this type
if [ ! -f "$QUANTIZED_OUTPUT_FILE" ]; then
    "$HOME/llama.cpp/build/bin/llama-quantize" "$ORIGINAL_FILE" "$QUANTIZED_OUTPUT_FILE" "$QUANT_TYPE" "$(($(nproc)/2))"
fi

# Check if we have generated the permuted version
if [ ! -f "$PERMUTED_FILE" ]; then
    python3 optimize_permutations.py "$IMATRIX_FILE" "$PERMS_FILE" --block-size 32 --super-block-size 256
    python3 apply_permutations.py "$ORIGINAL_FILE" "$PERMS_FILE" "$PERMUTED_FILE"
fi

# Check if permuted version already quantized to this type
if [ ! -f "$QUANTIZED_PERMUTED_FILE" ]; then
    "$HOME/llama.cpp/build/bin/llama-quantize" "$PERMUTED_FILE" "$QUANTIZED_PERMUTED_FILE" "$QUANT_TYPE" "$(($(nproc)/2))"
fi

echo
echo -n "Original BF16 perplexity: "
"$HOME/llama.cpp/build/bin/llama-perplexity" -m "$ORIGINAL_FILE" -f "$WIKITEXT" 2>&1 | grep "Final estimate:" | sed 's/.*PPL = \([0-9.]*\).*/\1/'

echo -n "Original $QUANT_TYPE perplexity: "
"$HOME/llama.cpp/build/bin/llama-perplexity" -m "$QUANTIZED_OUTPUT_FILE" -f "$WIKITEXT" 2>&1 | grep "Final estimate:" | sed 's/.*PPL = \([0-9.]*\).*/\1/'

echo -n "Permuted $QUANT_TYPE perplexity: "
"$HOME/llama.cpp/build/bin/llama-perplexity" -m "$QUANTIZED_PERMUTED_FILE" -f "$WIKITEXT" 2>&1 | grep "Final estimate:" | sed 's/.*PPL = \([0-9.]*\).*/\1/'
