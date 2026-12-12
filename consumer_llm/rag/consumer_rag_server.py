#!/usr/bin/env python3
"""
consumer-llm OpenAI-Compatible Citation-RAG Proxy Server (FastAPI).

Drop-in bridge connecting Open WebUI, AnythingLLM, Tavus CVI, Python openai SDK,
or any OpenAI client to your local Ollama `consumer-llm` (or stock `qwen2.5:7b` /
`gemma4` via pure RAG!) with automatic exact-source INEGI + pulse-mexico.com
citations injected on every turn.

Run:
  uvicorn rag.consumer_rag_server:app --host 127.0.0.1 --port 8096
Env vars:
  CONSUMER_UPSTREAM_BASE_URL  (default: http://localhost:11434/v1)
  CONSUMER_UPSTREAM_MODEL     (default: consumer-llm)
  CONSUMER_UPSTREAM_API_KEY   (default: ollama)
  CONSUMER_RAG_TOP_K          (default: 4)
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

from rag.consumer_rag_cli import ConsumerCitationRAG, detect_query_lang  # noqa: E402

UPSTREAM_BASE_URL = os.environ.get("CONSUMER_UPSTREAM_BASE_URL", "http://localhost:11434/v1").rstrip("/")
UPSTREAM_MODEL = os.environ.get("CONSUMER_UPSTREAM_MODEL", "consumer-llm")
UPSTREAM_API_KEY = os.environ.get("CONSUMER_UPSTREAM_API_KEY", "ollama")
DEFAULT_TOP_K = int(os.environ.get("CONSUMER_RAG_TOP_K", "4"))

app = FastAPI(
    title="consumer-llm Citation-RAG Gateway (INEGI + pulse-mexico.com)",
    version="1.0.0",
)
rag_engine = ConsumerCitationRAG()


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
            {"id": "consumer-llm-rag", "object": "model", "created": now, "owned_by": "mexico-inegi-pulse"},
            {"id": "consumer-llm", "object": "model", "created": now, "owned_by": "mexico-inegi-pulse"},
        ],
    }


@app.get("/v1/search")
def search_records(
    q: str, top_k: int = 5, doc_type: str | None = None, state_code: str | None = None
) -> dict[str, Any]:
    hits = rag_engine.search(q, top_k=top_k, doc_type=doc_type, state_code=state_code)
    return {"query": q, "count": len(hits), "results": hits}


def inject_rag(messages: list[dict[str, Any]], top_k: int = DEFAULT_TOP_K) -> tuple[list[dict[str, Any]], list[str]]:
    last_user = ""
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "user":
            c = messages[i].get("content", "")
            if isinstance(c, list):
                c = " ".join(str(p.get("text", "")) for p in c if isinstance(p, dict))
            last_user = str(c).strip()
            break
    if not last_user:
        return messages, []

    hits = rag_engine.search(last_user, top_k=top_k)
    citations = [h["citation"] for h in hits]
    if not hits:
        return messages, []

    ctx = rag_engine.format_context_block(hits, max_chars_per_hit=1600)
    q_lang = detect_query_lang(last_user)
    rag_sys = {
        "role": "system",
        "content": (
            "Use the verified official INEGI, pulse-mexico.com, and Global Innovation Management "
            "(3rd Edition, Ch. 1-6) records below to answer with exact numbers, CCIF/SCIAN codes, "
            "ideation frameworks, and bracketed source citations. Never fabricate statistics or "
            "page numbers not present in these records. Respond in "
            + ("Latin American Spanish.\n\n" if q_lang == "es" else "English.\n\n")
            + f"VERIFIED MARKET & IDEATION RECORDS:\n{ctx}"
        ),
    }
    augmented = [dict(m) for m in messages]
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
        messages, citations = inject_rag(messages, top_k=top_k)

    payload = {**body, "model": UPSTREAM_MODEL, "messages": messages}
    headers = {"Content-Type": "application/json"}
    if UPSTREAM_API_KEY:
        headers["Authorization"] = f"Bearer {UPSTREAM_API_KEY}"
    url = f"{UPSTREAM_BASE_URL}/chat/completions"

    if stream:
        async def event_stream():
            async with httpx.AsyncClient(timeout=180.0) as client:
                async with client.stream("POST", url, headers=headers, json=payload) as resp:
                    if resp.status_code != 200:
                        err = await resp.aread()
                        yield f"data: {json.dumps({'error': err.decode('utf-8', 'ignore')})}\n\n"
                        return
                    async for chunk in resp.aiter_bytes():
                        yield chunk

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"X-Consumer-Citations": json.dumps(citations, ensure_ascii=True)},
        )

    async with httpx.AsyncClient(timeout=180.0) as client:
        resp = await client.post(url, headers=headers, json=payload)
        if resp.status_code != 200:
            raise HTTPException(status_code=resp.status_code, detail=resp.text[:500])
        data = resp.json()
        data["consumer_citations"] = citations
        return JSONResponse(content=data)
