#!/usr/bin/env python3
"""
Install and pre-warm specialized `consumer-llm` and `gim-llm` models on the
Chicago Dual-Titan Ollama server (http://100.77.93.2:11434) via Ollama HTTP API.

Maxwell GTX TITAN X Speed Optimization:
- Primary live models (`consumer-llm`, `gim-llm`) run on `qwen2.5:3b` (2.39 GB VRAM,
  ~15.3 tok/s generation, 0.41-0.79s KV-cache TTFT — ~4-10x faster than 7B on 2015
  Maxwell hardware!) paired with full local Citation-RAG (`consumer_citation_rag.db`
  [3,543 records] + `gim_citation_rag.db` [632 pages]) on Hetzner.
- Deeper 7B editions (`consumer-llm-7b`, `gim-llm-7b`) are also installed from
  `qwen2.5:7b` for offline batch/CLI workflows.
- Ready for 1-command GGUF LoRA hot-swap whenever Colab/RTX weights are trained.
"""

from __future__ import annotations

import json
import httpx

CHICAGO_OLLAMA = "http://100.77.93.2:11434"

CONSUMER_LLM_SYSTEM = (
    "Eres consumer-llm, especialista en mercado mexicano (9 bases INEGI "
    "2024-2026: ENIGH, ENG, CE, DENUE, EMEC, IMCP, ENDUTIH, ENCO, INPC; "
    "pulse-mexico.com) e ideación (Gestión Global de la Innovación 3e, Cap. 1-6). "
    "Responde SIEMPRE en español claro (o inglés si te preguntan en inglés), "
    "cita fuente y año exactos del contexto y jamás inventes cifras."
)

GIM_LLM_SYSTEM = (
    "Eres gim-llm, especialista en Gestión Global de la Innovación "
    "(Global Innovation Management 3e, J. Christopher Westland, Cap. 1-14): "
    "Flujo de 5 Etapas, Mapas de Atributos, Caja Morfológica, Plataformas, "
    "Cadenas de Consumo, Estrategias de Entrada, PI y Empresa Agéntica. "
    "Responde en el idioma del usuario, cita capítulo y página y jamás inventes datos."
)

MODELS = [
    {
        "model": "consumer-llm",
        "from": "qwen2.5:3b",
        "system": CONSUMER_LLM_SYSTEM,
        "parameters": {"num_ctx": 4096, "temperature": 0.3, "top_p": 0.9, "repeat_penalty": 1.08},
    },
    {
        "model": "gim-llm",
        "from": "qwen2.5:3b",
        "system": GIM_LLM_SYSTEM,
        "parameters": {"num_ctx": 4096, "temperature": 0.3, "top_p": 0.9, "repeat_penalty": 1.08},
    },
    {
        "model": "consumer-llm-7b",
        "from": "qwen2.5:7b",
        "system": CONSUMER_LLM_SYSTEM,
        "parameters": {"num_ctx": 4096, "temperature": 0.35, "top_p": 0.9, "repeat_penalty": 1.08},
    },
    {
        "model": "gim-llm-7b",
        "from": "qwen2.5:7b",
        "system": GIM_LLM_SYSTEM,
        "parameters": {"num_ctx": 4096, "temperature": 0.35, "top_p": 0.9, "repeat_penalty": 1.08},
    },
]


def main() -> None:
    with httpx.Client() as c:
        # Unload old 7B/gemma4 runners so only fast 2.39 GB 3B stays pinned in VRAM
        for old_m in ("consumer-llm", "gim-llm", "qwen2.5:7b", "gemma4:latest"):
            try:
                c.post(f"{CHICAGO_OLLAMA}/api/generate", json={"model": old_m, "keep_alive": 0}, timeout=10.0)
            except Exception:
                pass

        for spec in MODELS:
            print(f"Creating '{spec['model']}' from '{spec['from']}' ...", flush=True)
            with c.stream("POST", f"{CHICAGO_OLLAMA}/api/create", json={**spec, "stream": True}, timeout=120.0) as r:
                r.raise_for_status()
                for ln in r.iter_lines():
                    if not ln:
                        continue
                    d = json.loads(ln)
                    if d.get("error"):
                        raise RuntimeError(d["error"])
            print(f"  [{spec['model']}] ready!", flush=True)

        # Permanently pin fast 3B runner in VRAM
        c.post(
            f"{CHICAGO_OLLAMA}/api/chat",
            json={
                "model": "consumer-llm",
                "messages": [{"role": "user", "content": "ok"}],
                "stream": False,
                "keep_alive": -1,
                "options": {"num_ctx": 4096, "num_predict": 1},
            },
            timeout=30.0,
        )
        tags = [m["name"] for m in c.get(f"{CHICAGO_OLLAMA}/api/tags", timeout=10.0).json().get("models", [])]
        ps = c.get(f"{CHICAGO_OLLAMA}/api/ps", timeout=10.0).json()
        print("\nInstalled models:", tags)
        print("Active VRAM (/api/ps):", json.dumps(ps, indent=2))


if __name__ == "__main__":
    main()
