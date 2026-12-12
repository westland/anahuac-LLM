#!/usr/bin/env bash
# One-command setup for NVIDIA Linux GPU machines (RTX 5060 Ti, RTX 4090, Dual-Titan, RunPod, Ubuntu/WSL2)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${SCRIPT_DIR}/.venv_unsloth"

echo "=== 1. Verifying NVIDIA GPU ==="
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv

echo "=== 2. Creating Python 3.12 virtual environment ==="
if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.12 "${VENV_DIR}"
    source "${VENV_DIR}/bin/activate"
    uv pip install --upgrade pip
    uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
    uv pip install -r "${SCRIPT_DIR}/requirements_unsloth.txt"
else
    python3.12 -m venv "${VENV_DIR}" 2>/dev/null || python3 -m venv "${VENV_DIR}"
    source "${VENV_DIR}/bin/activate"
    pip install --upgrade pip
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
    pip install -r "${SCRIPT_DIR}/requirements_unsloth.txt"
fi

echo ""
echo "Setup complete! Train consumer-llm with:"
echo "  source ${VENV_DIR}/bin/activate"
echo "  python ${SCRIPT_DIR}/train_consumer_llm_unsloth.py \\"
echo "      --train-file ${SCRIPT_DIR}/../../dataset/consumer_llm_train_messages.jsonl \\"
echo "      --val-file ${SCRIPT_DIR}/../../dataset/consumer_llm_val_messages.jsonl \\"
echo "      --output-dir ${SCRIPT_DIR}/../../outputs/consumer-llm-qwen2.5-7b \\"
echo "      --epochs 3 --batch-size 2 --grad-accum 8 --export-q4"
