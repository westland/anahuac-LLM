#!/usr/bin/env bash
# Deploy merged GGUF into Ollama (0.34.1+) on Linux/macOS and run bilingual EN+ES smoke tests
# Usage: ./create_ollama_model.sh /path/to/gim-llm-qwen2.5-7b-Q8_0.gguf [gim-llm]
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <path-to-gguf> [model-name]"
    exit 1
fi

GGUF_PATH="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
GGUF_DIR="$(dirname "${GGUF_PATH}")"
GGUF_FILE="$(basename "${GGUF_PATH}")"
MODEL_NAME="${2:-gim-llm}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELFILE_OUT="${GGUF_DIR}/Modelfile.${MODEL_NAME}"

sed "s|^FROM .*$|FROM ./${GGUF_FILE}|" "${SCRIPT_DIR}/Modelfile.gim-llm.q8" > "${MODELFILE_OUT}"

echo "=== Creating Ollama model '${MODEL_NAME}' from ${GGUF_PATH} ==="
(cd "${GGUF_DIR}" && ollama create "${MODEL_NAME}" -f "${MODELFILE_OUT}")

echo ""
echo "=== [EN Test] Five-Stage Innovation Workflow ==="
ollama run "${MODEL_NAME}" "Summarize Westland's Five-Stage Innovation Workflow and how it replaces the Business Model Canvas in 5 bullet points."

echo ""
echo "=== [ES Test] Tokenómica de la IA y Empresa Agéntica ==="
ollama run "${MODEL_NAME}" "En 5 puntos concisos, explica la tokenómica de la IA y el modelo circular de empresa agéntica del Capítulo 14."

echo ""
echo "SUCCESS! Run anytime with: ollama run ${MODEL_NAME}"
