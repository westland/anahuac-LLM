#!/usr/bin/env bash
# Turnkey Apple Silicon (Mac Studio M2/M3/M4 Ultra) LoRA Training & Q8_0 GGUF Export for gim-llm
# Requires: macOS on Apple Silicon (32 GB+ unified memory recommended), Python 3.11/3.12, Ollama
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VENV_DIR="${SCRIPT_DIR}/.venv_mlx"
OUT_DIR="${ROOT_DIR}/outputs/gim-llm-mlx"
ADAPTER_DIR="${ROOT_DIR}/outputs/gim-llm-mlx-adapters"
FUSED_HF_DIR="${OUT_DIR}/fused_fp16"
GGUF_DIR="${OUT_DIR}/gguf"
LLAMA_CPP_DIR="${OUT_DIR}/llama.cpp"

mkdir -p "${OUT_DIR}" "${GGUF_DIR}"

echo "=== 1. Setting up MLX virtual environment ==="
python3 -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip
pip install "mlx-lm>=0.22.0" sentencepiece protobuf gguf

echo "=== 2. Running Apple Silicon MLX LoRA fine-tuning (Qwen2.5-7B-Instruct) ==="
# Note: On a 64 GB+ Mac Studio, you can optionally switch model in mlx_lora_config.yaml
# to "Qwen/Qwen2.5-7B-Instruct" (full bf16) for zero base quantization loss.
mlx_lm.lora --config "${SCRIPT_DIR}/mlx_lora_config.yaml"

echo "=== 3. Fusing LoRA weights into standalone FP16 HuggingFace weights ==="
mlx_lm.fuse \
    --model "mlx-community/Qwen2.5-7B-Instruct-4bit" \
    --adapter-path "${ADAPTER_DIR}" \
    --save-path "${FUSED_HF_DIR}" \
    --de-quantize

echo "=== 4. Converting fused FP16 weights to Q8_0 GGUF (via llama.cpp) ==="
if [ ! -d "${LLAMA_CPP_DIR}" ]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "${LLAMA_CPP_DIR}"
fi
python "${LLAMA_CPP_DIR}/convert_hf_to_gguf.py" \
    "${FUSED_HF_DIR}" \
    --outfile "${GGUF_DIR}/gim-llm-qwen2.5-7b-Q8_0.gguf" \
    --outtype q8_0

echo "=== 5. Deploying to Ollama (0.34.1+ unified GGUF) ==="
cp "${ROOT_DIR}/training_bundle/ollama/Modelfile.gim-llm.q8" "${GGUF_DIR}/Modelfile"
if command -v ollama >/dev/null 2>&1; then
    (cd "${GGUF_DIR}" && ollama create gim-llm -f Modelfile)
    echo "SUCCESS: Run 'ollama run gim-llm' to chat with your fine-tuned bilingual GIM model!"
else
    echo "Ollama not found in PATH. Install Ollama, then run:"
    echo "  cd \"${GGUF_DIR}\" && ollama create gim-llm -f Modelfile"
fi
