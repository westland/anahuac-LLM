#!/usr/bin/env bash
# Turnkey Apple Silicon (Mac Studio M2/M3/M4 Ultra) MLX LoRA + Q8_0 GGUF Export for consumer-llm
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VENV_DIR="${SCRIPT_DIR}/.venv_mlx"
OUT_DIR="${ROOT_DIR}/outputs/consumer-llm-mlx"
ADAPTER_DIR="${ROOT_DIR}/outputs/consumer-llm-mlx-adapters"
FUSED_HF_DIR="${OUT_DIR}/fused_fp16"
GGUF_DIR="${OUT_DIR}/gguf"
LLAMA_CPP_DIR="${OUT_DIR}/llama.cpp"

mkdir -p "${OUT_DIR}" "${GGUF_DIR}"

python3 -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip
pip install "mlx-lm>=0.22.0" sentencepiece protobuf gguf

mlx_lm.lora --config "${SCRIPT_DIR}/mlx_lora_config.yaml"

mlx_lm.fuse \
    --model "mlx-community/Qwen2.5-7B-Instruct-4bit" \
    --adapter-path "${ADAPTER_DIR}" \
    --save-path "${FUSED_HF_DIR}" \
    --de-quantize

if [ ! -d "${LLAMA_CPP_DIR}" ]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "${LLAMA_CPP_DIR}"
fi
python "${LLAMA_CPP_DIR}/convert_hf_to_gguf.py" \
    "${FUSED_HF_DIR}" \
    --outfile "${GGUF_DIR}/consumer-llm-qwen2.5-7b-Q8_0.gguf" \
    --outtype q8_0

cp "${ROOT_DIR}/training_bundle/ollama/Modelfile.consumer-llm.q8" "${GGUF_DIR}/Modelfile"
if command -v ollama >/dev/null 2>&1; then
    (cd "${GGUF_DIR}" && ollama create consumer-llm -f Modelfile)
    echo "SUCCESS: Run 'ollama run consumer-llm'!"
else
    echo "Install Ollama, then run: cd \"${GGUF_DIR}\" && ollama create consumer-llm -f Modelfile"
fi
