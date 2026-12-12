#!/usr/bin/env bash
# Alternative to Ollama when you want to hot-swap MULTIPLE separate LoRA adapters
# (e.g., GIM textbook LoRA + INEGI Yucatán LoRA) on top of ONE shared Qwen2.5-7B base model!
# Note: Ollama 0.34.1+ removed standalone ADAPTER loading; llama.cpp llama-server still supports --lora natively.
#
# Step 1: Convert your saved Unsloth LoRA adapter directory into a tiny ~160 MB LoRA GGUF:
#   python /path/to/llama.cpp/convert_lora_to_gguf.py \
#       --base Qwen/Qwen2.5-7B-Instruct \
#       --outfile outputs/gim-llm-lora-f16.gguf \
#       outputs/gim-llm-qwen2.5-7b/lora_adapter
#
# Step 2: Launch OpenAI-compatible llama-server with the shared base GGUF + GIM LoRA:
set -euo pipefail

BASE_GGUF="${1:-./Qwen2.5-7B-Instruct-Q8_0.gguf}"
LORA_GGUF="${2:-./gim-llm-lora-f16.gguf}"
PORT="${3:-8088}"

echo "Launching llama-server on http://127.0.0.1:${PORT}/v1 ..."
echo "  Base model: ${BASE_GGUF}"
echo "  LoRA adapter: ${LORA_GGUF}"

exec llama-server \
    --model "${BASE_GGUF}" \
    --lora "${LORA_GGUF}" \
    --ctx-size 8192 \
    --n-gpu-layers 99 \
    --host 127.0.0.1 \
    --port "${PORT}" \
    --alias "gim-llm"
