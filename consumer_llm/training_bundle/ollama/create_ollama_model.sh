#!/usr/bin/env bash
# Deploy merged GGUF into Ollama (0.34.1+) on Linux/macOS and run bilingual ES+EN smoke tests
# Usage: ./create_ollama_model.sh /path/to/consumer-llm-qwen2.5-7b-Q8_0.gguf [consumer-llm]
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <path-to-gguf> [model-name]"
    exit 1
fi

GGUF_PATH="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
GGUF_DIR="$(dirname "${GGUF_PATH}")"
GGUF_FILE="$(basename "${GGUF_PATH}")"
MODEL_NAME="${2:-consumer-llm}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELFILE_OUT="${GGUF_DIR}/Modelfile.${MODEL_NAME}"

sed "s|^FROM .*$|FROM ./${GGUF_FILE}|" "${SCRIPT_DIR}/Modelfile.consumer-llm.q8" > "${MODELFILE_OUT}"

echo "=== Creating Ollama model '${MODEL_NAME}' from ${GGUF_PATH} ==="
(cd "${GGUF_DIR}" && ollama create "${MODEL_NAME}" -f "${MODELFILE_OUT}")

echo ""
echo "=== [ES Test] Suministro de agua y electricidad (INEGI + pulse-mexico) ==="
ollama run "${MODEL_NAME}" "Resume el mercado de suministro de agua (CCIF 0441) y electricidad residencial (CCIF 0451) en México combinando ENIGH 2024, DENUE 2026 y pulse-mexico.com."

echo ""
echo "=== [EN Test] Mexico E-Commerce & Channels ==="
ollama run "${MODEL_NAME}" "Summarize Mexico e-commerce adoption and main barriers in ENDUTIH 2025 alongside ENIGH 2024 cash vs digital dynamics."

echo ""
echo "=== [ES Fused Ideation Test] GIM Ch. 2 Feature Map + INEGI/pulse-mexico ==="
ollama run "${MODEL_NAME}" "Aplica el Mapa de Atributos 3x3 y la sustracción de características (Capítulo 2 de Gestión Global de la Innovación) para diseñar un negocio que resuelva los dolores de suministro de agua (CCIF 0441) reportados en pulse-mexico.com y ENIGH 2024."
