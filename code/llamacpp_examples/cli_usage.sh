#!/bin/bash
# LlamaCPP CLI Usage Examples
#
# This script demonstrates common llama.cpp command-line operations including:
# 1. Basic text generation with the main executable
# 2. Server mode for API access
# 3. Model quantization
# 4. Different sampling strategies
#
# Prerequisites:
# - llama.cpp built from source (see install_llamacpp.sh)
# - GGUF model file downloaded
#
# Usage:
#   chmod +x cli_usage.sh
#   ./cli_usage.sh /path/to/model.gguf

set -e

# Configuration
MODEL_PATH="${1:-./models/llama-2-7b.Q4_K_M.gguf}"
LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp}"
MAIN_BIN="$LLAMA_DIR/build/bin/llama-cli"
SERVER_BIN="$LLAMA_DIR/build/bin/llama-server"
QUANTIZE_BIN="$LLAMA_DIR/build/bin/llama-quantize"

echo "============================================================"
echo "LlamaCPP CLI Usage Examples"
echo "============================================================"
echo "Model: $MODEL_PATH"
echo "LlamaCPP directory: $LLAMA_DIR"
echo "------------------------------------------------------------"

# Check if binaries exist
if [ ! -f "$MAIN_BIN" ]; then
    echo "Error: llama-cli not found at $MAIN_BIN"
    echo "Please build llama.cpp first or set LLAMA_DIR environment variable."
    exit 1
fi

if [ ! -f "$MODEL_PATH" ]; then
    echo "Error: Model file not found at $MODEL_PATH"
    echo "Usage: ./cli_usage.sh /path/to/model.gguf"
    exit 1
fi

# ============================================================
# Example 1: Basic Text Generation
# ============================================================
echo ""
echo "============================================================"
echo "EXAMPLE 1: Basic Text Generation"
echo "============================================================"
echo "Command: llama-cli -m MODEL -p PROMPT -n TOKENS"
echo "------------------------------------------------------------"

$MAIN_BIN \
    -m "$MODEL_PATH" \
    -p "Explain what a neural network is:" \
    -n 100 \
    --temp 0.7 \
    --top-p 0.9 \
    --top-k 40 \
    2>/dev/null

echo ""
echo "------------------------------------------------------------"

# ============================================================
# Example 2: Interactive Chat Mode
# ============================================================
echo ""
echo "============================================================"
echo "EXAMPLE 2: Interactive Mode (showing command only)"
echo "============================================================"
echo "This command starts an interactive session:"
echo ""
echo "  $MAIN_BIN \\"
echo "      -m $MODEL_PATH \\"
echo "      -i \\"
echo "      --interactive-first \\"
echo "      -r 'User:' \\"
echo "      --in-prefix ' ' \\"
echo "      -p 'A chat between a user and an assistant.'"
echo ""
echo "Press Ctrl+C to exit interactive mode."
echo "------------------------------------------------------------"

# ============================================================
# Example 3: Different Sampling Strategies
# ============================================================
echo ""
echo "============================================================"
echo "EXAMPLE 3: Sampling Strategy Comparison"
echo "============================================================"

echo ""
echo "Low temperature (0.1) - More deterministic:"
echo "------------------------------------------------------------"
$MAIN_BIN \
    -m "$MODEL_PATH" \
    -p "The capital of France is" \
    -n 20 \
    --temp 0.1 \
    2>/dev/null

echo ""
echo "High temperature (0.9) - More creative:"
echo "------------------------------------------------------------"
$MAIN_BIN \
    -m "$MODEL_PATH" \
    -p "The capital of France is" \
    -n 20 \
    --temp 0.9 \
    2>/dev/null

echo ""
echo "------------------------------------------------------------"

# ============================================================
# Example 4: Context and Memory Settings
# ============================================================
echo ""
echo "============================================================"
echo "EXAMPLE 4: Context Window Configuration"
echo "============================================================"
echo "Command options for memory management:"
echo ""
echo "  -c, --ctx-size N     Context size (default: 512)"
echo "  -b, --batch-size N   Batch size for prompt processing"
echo "  --memory-f32         Use 32-bit floats for memory"
echo "  --mlock              Force system to keep model in RAM"
echo ""
echo "Example with larger context:"
echo "  llama-cli -m model.gguf -c 4096 -p 'prompt' -n 100"
echo "------------------------------------------------------------"

# ============================================================
# Example 5: GPU Acceleration
# ============================================================
echo ""
echo "============================================================"
echo "EXAMPLE 5: GPU Offloading"
echo "============================================================"
echo "To use GPU acceleration (requires CUDA/Metal build):"
echo ""
echo "  -ngl, --n-gpu-layers N    Layers to offload to GPU"
echo "  --main-gpu N              GPU to use for scratch/small tensors"
echo "  --tensor-split SPLIT      Ratio to split tensors across GPUs"
echo ""
echo "Example with GPU offloading:"
echo "  llama-cli -m model.gguf -ngl 35 -p 'prompt' -n 100"
echo "------------------------------------------------------------"

# ============================================================
# Example 6: Server Mode
# ============================================================
echo ""
echo "============================================================"
echo "EXAMPLE 6: Server Mode (API endpoint)"
echo "============================================================"
echo "Start server (run in separate terminal):"
echo ""
echo "  $SERVER_BIN \\"
echo "      -m $MODEL_PATH \\"
echo "      --host 0.0.0.0 \\"
echo "      --port 8080 \\"
echo "      -c 2048"
echo ""
echo "Then query with curl:"
echo ""
echo "  curl http://localhost:8080/completion \\"
echo "      -H 'Content-Type: application/json' \\"
echo "      -d '{\"prompt\": \"Hello\", \"n_predict\": 50}'"
echo "------------------------------------------------------------"

# ============================================================
# Example 7: Model Quantization
# ============================================================
echo ""
echo "============================================================"
echo "EXAMPLE 7: Model Quantization"
echo "============================================================"
echo "Convert model to different quantization levels:"
echo ""
echo "  $QUANTIZE_BIN input.gguf output.gguf QUANT_TYPE"
echo ""
echo "Available quantization types:"
echo "  Q4_0  - 4-bit (small, fast, lower quality)"
echo "  Q4_K_M - 4-bit with K-quants (balanced)"
echo "  Q5_K_M - 5-bit with K-quants (better quality)"
echo "  Q8_0  - 8-bit (larger, higher quality)"
echo "  F16   - 16-bit float (original quality)"
echo ""
echo "Example:"
echo "  llama-quantize model-f16.gguf model-q4.gguf Q4_K_M"
echo "------------------------------------------------------------"

# ============================================================
# Example 8: Performance Benchmarking
# ============================================================
echo ""
echo "============================================================"
echo "EXAMPLE 8: Performance Metrics"
echo "============================================================"
echo "Running quick benchmark..."
echo "------------------------------------------------------------"

START_TIME=$(date +%s.%N)

$MAIN_BIN \
    -m "$MODEL_PATH" \
    -p "Write a function to calculate factorial:" \
    -n 50 \
    --temp 0.7 \
    2>/dev/null

END_TIME=$(date +%s.%N)
ELAPSED=$(echo "$END_TIME - $START_TIME" | bc)

echo ""
echo "------------------------------------------------------------"
echo "Generation completed in ${ELAPSED}s"
echo "------------------------------------------------------------"

echo ""
echo "============================================================"
echo "All CLI examples completed!"
echo "============================================================"
echo ""
echo "Key flags reference:"
echo "  -m MODEL     Model file path"
echo "  -p PROMPT    Input prompt"
echo "  -n TOKENS    Max tokens to generate"
echo "  --temp T     Temperature (0.0-2.0)"
echo "  --top-p P    Nucleus sampling (0.0-1.0)"
echo "  --top-k K    Top-k sampling"
echo "  -c CTX       Context window size"
echo "  -ngl N       GPU layers to offload"
echo "  -i           Interactive mode"
echo "  --help       Show all options"
echo ""
