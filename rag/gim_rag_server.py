#!/usr/bin/env python3
"""
gim-llm OpenAI-Compatible Citation-RAG Proxy Server (FastAPI).

Drop-in bridge between any OpenAI-compatible client (Open WebUI, AnythingLLM,
Tavus CVI, curl, Python openai SDK, or gim_companion) and your fine-tuned
Ollama `gim-llm` model (or any fallback endpoint).

Automatically retrieves exact book & PDF page citations from rag/gim_citation_rag.db
and injects verified excerpts into the prompt before forwarding to Ollama.

Run:
  uvicorn rag.gim_rag_server:app --host 127.0.0.1 --port 8095
Env vars:
  GIM_UPSTREAM_BASE_URL  (default: http://localhost:11434/v1)
  GIM_UPSTREAM_MODEL     (default: gim-llm)
  GIM_UPSTREAM_API_KEY   (default: ollama)
  GIM_RAG_TOP_K          (default: 4)
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag.gim_rag_cli import GIMCitationRAG, detect_query_lang  # noqa: E402

UPSTREAM_BASE_URL = os.environ.get(
    "GIM_UPSTREAM_BASE_URL", "http://localhost:11434/v1"
).rstrip("/")
UPSTREAM_MODEL = os.environ.get("GIM_UPSTREAM_MODEL", "gim-llm")
UPSTREAM_API_KEY = os.environ.get("GIM_UPSTREAM_API_KEY", "ollama")
DEFAULT_TOP_K = int(os.environ.get("GIM_RAG_TOP_K", "4"))

app = FastAPI(
    title="gim-llm Citation-RAG Gateway",
    version="1.0.0",
    description="OpenAI-compatible Citation-RAG gateway pairing gim-llm with all 632 pages of GIM 3e (EN & ES).",
)
rag_engine = GIMCitationRAG()


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "upstream_base_url": UPSTREAM_BASE_URL,
        "upstream_model": UPSTREAM_MODEL,
        "rag_db": str(rag_engine.db_path),
    }


@app.get("/v1/models")
def list_models() -> dict[str, Any]:
    now = int(time.time())
    return {
        "object": "list",
        "data": [
            {
                "id": "gim-llm-rag",
                "object": "model",
                "created": now,
                "owned_by": "westland-gim-3e",
            },
            {
                "id": "gim-llm",
                "object": "model",
                "created": now,
                "owned_by": "westland-gim-3e",
            },
        ],
    }


@app.get("/v1/search")
def search_citations(q: str, top_k: int = 5, lang: str = "auto", chapter: int | None = None) -> dict[str, Any]:
    hits = rag_engine.search_pages(q, top_k=top_k, lang=lang, chapter=chapter)
    return {"query": q, "count": len(hits), "results": hits}


def inject_rag_into_messages(
    messages: list[dict[str, Any]], top_k: int = DEFAULT_TOP_K
) -> tuple[list[dict[str, Any]], list[str]]:
    # Find latest user message
    last_user_idx = -1
    last_user_text = ""
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "user":
            content = messages[i].get("content", "")
            if isinstance(content, list):
                content = " ".join(
                    str(p.get("text", "")) for p in content if isinstance(p, dict)
                )
            last_user_text = str(content).strip()
            last_user_idx = i
            break

    if last_user_idx == -1 or not last_user_text:
        return messages, []

    hits = rag_engine.search_pages(last_user_text, top_k=top_k, lang="auto")
    citations = [h["citation"] for h in hits]
    if not hits:
        return messages, []

    ctx_block = rag_engine.format_context_block(hits, max_chars_per_hit=1500)
    q_lang = detect_query_lang(last_user_text)
    rag_instruction = (
        "Use the verified Global Innovation Management (3rd Edition) / Gestión Global "
        "de la Innovación (3.ª edición) passages below when citing exact statistics, "
        "tables, dates, or page numbers. Cite them in brackets exactly as labeled. "
        "Respond in " + ("Latin American Spanish." if q_lang == "es" else "English.")
    )

    augmented = [dict(m) for m in messages]
    rag_sys = {
        "role": "system",
        "content": f"{rag_instruction}\n\nVERIFIED CITATION CONTEXT:\n{ctx_block}",
    }
    if augmented and augmented[0].get("role") == "system":
        augmented.insert(1, rag_sys)
    else:
        augmented.insert(0, rag_sys)
    return augmented, citations


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> Any:
    body = await request.json()
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise HTTPException(status_code=400, detail="Missing 'messages' array.")

    use_rag = body.pop("use_rag", True)
    top_k = int(body.pop("rag_top_k", DEFAULT_TOP_K))
    stream = bool(body.get("stream", False))

    citations: list[str] = []
    if use_rag:
        messages, citations = inject_rag_into_messages(messages, top_k=top_k)

    upstream_payload = {
        **body,
        "model": UPSTREAM_MODEL,
        "messages": messages,
    }
    headers = {"Content-Type": "application/json"}
    if UPSTREAM_API_KEY:
        headers["Authorization"] = f"Bearer {UPSTREAM_API_KEY}"

    url = f"{UPSTREAM_BASE_URL}/chat/completions"

    if stream:
        async def event_stream():
            async with httpx.AsyncClient(timeout=180.0) as client:
                async with client.stream(
                    "POST", url, headers=headers, json=upstream_payload
                ) as resp:
                    if resp.status_code != 200:
                        err = await resp.aread()
                        yield f"data: {json.dumps({'error': err.decode('utf-8', 'ignore')})}\n\n"
                        return
                    async for chunk in resp.aiter_bytes():
                        yield chunk

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"X-GIM-Citations": json.dumps(citations, ensure_ascii=True)},
        )

    async with httpx.AsyncClient(timeout=180.0) as client:
        resp = await client.post(url, headers=headers, json=upstream_payload)
        if resp.status_code != 200:
            raise HTTPException(status_code=resp.status_code, detail=resp.text[:500])
        data = resp.json()
        data["gim_citations"] = citations
        return JSONResponse(content=data)
