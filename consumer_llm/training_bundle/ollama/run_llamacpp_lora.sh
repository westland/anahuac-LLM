#!/usr/bin/env bash
# Dynamic Multi-LoRA Serving via llama.cpp (`llama-server --lora`):
# Ideal when you want to run BOTH `consumer-llm` (INEGI + pulse-mexico) AND `gim-llm`
# (Global Innovation Management 3e) as tiny ~160 MB LoRA adapters on top of ONE shared
# Qwen2.5-7B-Instruct-Q8_0.gguf base model (since Ollama 0.34.1+ dropped ADAPTER loading).
#
# Convert your saved Unsloth adapter to LoRA GGUF:
#   python /path/to/llama.cpp/convert_lora_to_gguf.py \
#       --base Qwen/Qwen2.5-7B-Instruct \
#       --outfile outputs/consumer-llm-lora-f16.gguf \
#       outputs/consumer-llm-qwen2.5-7b/lora_adapter
set -euo pipefail

BASE_GGUF="${1:-./Qwen2.5-7B-Instruct-Q8_0.gguf}"
LORA_GGUF="${2:-./consumer-llm-lora-f16.gguf}"
PORT="${3:-8089}"

echo "Launching llama-server on http://127.0.0.1:${PORT}/v1 ..."
echo "  Base model:   ${BASE_GGUF}"
echo "  LoRA adapter: ${LORA_GGUF}"

exec llama-server \
    --model "${BASE_GGUF}" \
    --lora "${LORA_GGUF}" \
    --ctx-size 8192 \
    --n-gpu-layers 99 \
    --host 127.0.0.1 \
    --port "${PORT}" \
    --alias "consumer-llm"
