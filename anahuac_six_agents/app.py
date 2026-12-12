"""
Portal Unificado FastAPI — Seis Agentes de IA · Universidad Anáhuac Mayab
Ruta de Emprendimiento (2.º y 4.º Semestre · Ciclo 202710)
Dominio: https://anahuac-agentes.com/ (Hetzner 89.167.22.10 · Puerto 8090)

Integra:
1. Portal Web con 6 menús desplegables independientes (Camila, Valeria, Diego, Mateo, León, Alex)
2. Gateway OpenAI-compatible SSE (/api/agents/v1/chat/completions) para los 6 Avatares Tavus
   conectados directamente a DeepInfra Serverless API (Qwen/Qwen2.5-72B-Instruct + google/gemma-4-26B-A4B-it, cero dependencia del servidor en Chicago)
3. Conexión SQLite solo lectura en vivo a anahuac_opportunity_register.db (INEGI DENUE/SAIC/ENIGH,
   DataMéxico, MercadoLibre y MexConsumerPulse) para Camila y Valeria
4. Generación, descarga y archivo privado de Minutas PDF oficiales (Parte A + Parte B)
5. Evaluador de Videopitch Fase 2 (MP4, ZIP por lote, YouTube, Google Drive, OneDrive) con doble
   evaluación independiente, 3.ª mediana, Top 80, zona #71–90, auditoría 10% y exportación Excel/CSV
6. Archivo Docente Privado con purga de fin de semestre (Mayo 2027) únicamente tras confirmación explícita

© J. Christopher Westland, todos los derechos reservados
"""

import asyncio
import csv
import io
import json
import os
import re
import shutil
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agents_config import (
    ADMIN_PIN,
    AGENT_ORDER,
    ANCHOR_SCALE_1_5,
    BASE_DIR,
    CHAT_COMPACT_PROMPTS,
    CHICAGO_OLLAMA_BASE_URL,
    CHICAGO_VOICE_NUM_CTX,
    CONSUMER_LLM_MODEL,
    CONSUMER_VOICE_LLM_MODEL,
    COPYRIGHT_TEXT,
    DEEPINFRA_API_KEY,
    DEEPINFRA_BASE_URL,
    DEEPINFRA_CHAT_URL,
    DEEPINFRA_FALLBACK_ENABLED,
    DEEPINFRA_FALLBACK_MODEL,
    DEEP_REASONING_MODEL,
    GIM_LLM_MODEL,
    GIM_VOICE_LLM_MODEL,
    LIVE_CHAT_MODEL,
    LLM_PROVIDER,
    PUBLIC_LLM_GATEWAY_URL,
    RUBRIC_FASE1_2DO,
    RUBRIC_FASE1_4TO,
    TAVUS_API_BASE,
    TAVUS_API_KEY,
    VISION_MODEL,
    VOICE_COMPACT_PROMPTS,
    VOICE_SHORT_GREETINGS,
    check_chicago_and_fallback_health,
    deepinfra_headers,
    detect_and_redact_pii,
    detect_do_it_for_me,
    detect_generate_minuta_command,
    get_agent_chicago_model,
    get_fase2_rubric,
    llm_chat_sync,
    load_agents_config,
    load_section11_config,
    prewarm_chicago_model,
    save_section11_config,
    stream_chicago_chat,
)
from minuta_pdf_generator import extract_minuta_structured, render_minuta_pdf
from specialized_rag import (
    format_compact_rag_note,
    get_specialized_rag_status,
    search_consumer_rag,
    search_gim_rag,
)
from sqlite_inegi_rag import get_inegi_db_status, query_inegi_sqlite_for_ideation
from storage_db import (
    PURGE_CONFIRM_PHRASE,
    append_message,
    create_or_update_session,
    execute_confirmed_purge,
    get_latest_active_session_for_agent,
    get_minuta_record,
    get_session,
    get_session_messages,
    get_storage_summary,
    list_minutas,
    list_sessions,
    list_video_evaluations,
    save_minuta_record,
    save_video_evaluation,
    update_video_rankings_in_db,
)
from video_pitch_evaluator import (
    compute_calibration_report,
    compute_top80_ranking_and_reliability,
    evaluate_videopitch,
    export_evaluations_to_csv_bytes,
    export_evaluations_to_excel_bytes,
)

STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"
UPLOADS_DIR = BASE_DIR / "uploads"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="Universidad Anáhuac Mayab — Seis Agentes de IA (Ruta de Emprendimiento 202710)"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.middleware("http")
async def enforce_https_and_security_headers(request: Request, call_next):
    host = (request.headers.get("host") or "").split(":")[0].lower()
    xf_proto = (request.headers.get("x-forwarded-proto") or "").lower()
    cf_vis = request.headers.get("cf-visitor") or ""
    is_http_external = (xf_proto == "http") or ('"scheme":"http"' in cf_vis.replace(" ", "").lower())
    if is_http_external and host in ("anahuac-agentes.com", "www.anahuac-agentes.com"):
        qs = f"?{request.url.query}" if request.url.query else ""
        return RedirectResponse(url=f"https://{host}{request.url.path}{qs}", status_code=301)
    response = await call_next(request)
    response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


@app.get("/robots.txt", include_in_schema=False)
async def serve_robots():
    return PlainTextResponse("User-agent: *\nAllow: /\n")

ACTIVE_ROOMS: Dict[str, Dict[str, Any]] = {}
BATCH_JOBS: Dict[str, Dict[str, Any]] = {}
# Preserves exact enriched user messages across multi-turn Tavus history for 90%+ Chicago KV-cache hits
VOICE_TURN_PREFIX_CACHE: Dict[str, Dict[str, str]] = {}
VOICE_SEEN_CITES: Dict[str, set] = {}
# Optional one-flag switch to route live Tavus voice through DeepInfra (~0.55s TTFT) while keeping Chicago for Web Chat
VOICE_LLM_FAST_DEEPINFRA = os.getenv("VOICE_LLM_FAST_DEEPINFRA", "0").strip().lower() in ("1", "true", "yes")
_EARLY_OPENER_COMMA_RE = re.compile(
    r"^(?:¡?(?:claro|perfecto|exacto|entendido|excelente|muy bien|buena idea|buen punto|"
    r"es cierto|sin duda|tiene sentido|interesante|de acuerdo|totalmente|gracias|"
    r"qué bien|que bien|qué buena idea|que buena idea|hola|súper|super|genial|excelente idea|excelente punto))[,;]$",
    re.IGNORECASE,
)


def _short_voice_rag_note(hit: Dict[str, Any], max_chars: int = 80) -> str:
    """Compact ~22-token Citation-RAG snippet for fast live voice prefill on Maxwell GPUs."""
    raw_cite = str(hit.get("citation") or "").strip("[] ")
    # Trim verbose parenthetical chapter subtitles from citation tag
    short_cite = re.sub(r"\([^)]*\)", "", raw_cite)
    short_cite = re.sub(r"\s+", " ", short_cite).strip(" ,;-")[:42]
    snip = str(hit.get("snippet") or "").strip()[:max_chars].rstrip()
    return f"{short_cite}: {snip}" if short_cite else snip


@app.on_event("startup")
def _startup_prewarm_chicago() -> None:
    """Keep dedicated Chicago Dual-Titan voice models (`consumer-llm-q4` + `gim-llm-q4`) permanently warm at boot."""
    def _warm_both() -> None:
        prewarm_chicago_model("camila", voice_mode=True)
        prewarm_chicago_model("mateo", voice_mode=True)
    threading.Thread(target=_warm_both, daemon=True).start()


# =============================================================================
# MODELOS PYDANTIC
# =============================================================================

class LaunchRoomRequest(BaseModel):
    agent_key: str
    session_id: Optional[str] = None
    team_name: Optional[str] = "Equipo Anáhuac"
    members_text: Optional[str] = ""
    project_name: Optional[str] = ""
    category: Optional[str] = "Emprendimiento"
    session_label: Optional[str] = ""
    force_new: bool = False


class EndRoomRequest(BaseModel):
    agent_key: str
    conversation_id: Optional[str] = None


class ChatTurnRequest(BaseModel):
    agent_key: str
    session_id: Optional[str] = None
    message: str
    team_name: Optional[str] = "Equipo Anáhuac"
    members_text: Optional[str] = ""
    project_name: Optional[str] = ""
    category: Optional[str] = "Emprendimiento"
    session_label: Optional[str] = ""


class GenerateMinutaRequest(BaseModel):
    session_id: str
    is_partial: bool = False


class PurgeExecuteRequest(BaseModel):
    admin_pin: str
    confirm_phrase: str
    ask_confirmed: bool = False
    scope: str = "all"
    admin_note: Optional[str] = ""


class Section11UpdateRequest(BaseModel):
    admin_pin: str
    config: Dict[str, Any]


class CalibrationRequest(BaseModel):
    records: List[Dict[str, Any]]


# =============================================================================
# UTILIDADES TAVUS Y DEEPINFRA SERVERLESS
# =============================================================================

_TAVUS_META_TAG_RE = re.compile(r"<user_audio_analysis>.*?</user_audio_analysis>\s*", re.DOTALL | re.IGNORECASE)


def _strip_tavus_tags(text: str) -> str:
    return _TAVUS_META_TAG_RE.sub("", text or "").strip()


def _is_tavus_active(conv_id: Optional[str]) -> bool:
    if not conv_id or conv_id.startswith("local-"):
        return False
    try:
        req = urllib.request.Request(
            f"{TAVUS_API_BASE}/conversations/{conv_id}",
            headers={"x-api-key": TAVUS_API_KEY},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("status") == "active"
    except Exception:
        return False


def _end_tavus_conversation(conv_id: Optional[str]) -> None:
    if not conv_id or conv_id.startswith("local-"):
        return
    try:
        req = urllib.request.Request(
            f"{TAVUS_API_BASE}/conversations/{conv_id}/end",
            data=b"{}",
            headers={"x-api-key": TAVUS_API_KEY, "Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=5)
    except Exception:
        pass


def _infer_agent_key(headers: Any, body: Dict[str, Any], messages: List[Dict[str, str]]) -> str:
    h = (headers.get("x-anahuac-agent") or "").strip().lower()
    if h in AGENT_ORDER:
        return h
    b = str(body.get("agent") or body.get("agent_key") or "").strip().lower()
    if b in AGENT_ORDER:
        return b
    blob = " ".join(m.get("content", "") for m in messages if m.get("role") in ("system", "assistant")).lower()
    for k in AGENT_ORDER:
        if f"eres {k}" in blob or f"soy {k}" in blob:
            return k
    return "camila"


def _normalize_msg_content(msg: Dict[str, Any]) -> str:
    raw = msg.get("content", "")
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        return " ".join(
            str(x.get("text") or "") if isinstance(x, dict) else str(x)
            for x in raw
        )
    return str(raw or "")


def _build_dynamic_system_prompt(
    agent: Dict[str, Any],
    session: Optional[Dict[str, Any]],
    user_history_text: str,
    do_it_count: int = 0,
    pii_hits: Optional[List[str]] = None,
    video_concise: bool = False,
) -> Tuple[str, Optional[Dict[str, Any]]]:
    if video_concise:
        parts = [VOICE_COMPACT_PROMPTS.get(agent["key"], agent["system_prompt"][:1200])]
    else:
        parts = [agent["system_prompt"]]

    if session:
        parts.append(
            f"\nSesión actual: Equipo={session.get('team_name') or 'Equipo Anáhuac'} | "
            f"Integrantes={session.get('members_text') or 'Por confirmar'} | "
            f"Proyecto={session.get('project_name') or 'Por definir'} | "
            f"Categoría={session.get('category') or 'Emprendimiento'} | "
            f"Sesión={session.get('session_label') or (agent['sessions'][0] if agent['sessions'] else '')}"
        )

    # Inject Section 11 Camila HMW Catalog (concise in live voice mode)
    if agent["key"] == "camila":
        sec11 = load_section11_config()
        cat_items = sec11.get("camila_hmw_challenges_catalog") or []
        if cat_items:
            lim = 2 if video_concise else 6
            cat_lines = "\n".join(f"- ({c.get('category')}): {c.get('challenge')}" for c in cat_items[:lim])
            parts.append("\nRetos HMW de referencia (solo si siguen atorados):\n" + cat_lines)

    rag_result = None
    if agent.get("uses_inegi_sqlite"):
        rag_result = query_inegi_sqlite_for_ideation(user_history_text, semester=int(agent["semester"]))
        if video_concise:
            # Compact top-2 facts for ultra-fast <0.5s prompt prefill on live Tavus calls
            rag_brief = []
            for b in (rag_result.get("benchmarks") or [])[:1]:
                rag_brief.append(
                    f"DATO INEGI DENUE/SAIC (2024): SCIAN {b.get('scian_code')} ({b.get('sector_name')}) "
                    f"Mérida {b.get('merida_units_per_100k')} vs ciudades pares (arbitraje {b.get('arbitrage_multiplier')}x)."
                )
            for p in (rag_result.get("pain_points") or [])[:1]:
                rag_brief.append(
                    f"DATO MexConsumerPulse (2025-2026): queja en {p.get('city')}: «{str(p.get('title') or '')[:90]}»."
                )
            if rag_brief:
                parts.append("\nEvidencia INEGI/SQLite verificada (cita fuente y año):\n" + "\n".join(rag_brief))
            else:
                parts.append("\nSin dato directo en SQLite; si piden cifra di «No tengo un dato confiable sobre esto; ¿cómo podrían conseguirlo?».")
        else:
            parts.append("\n" + rag_result["prompt_context"])

    # For León & Alex live debrief sessions, inject top recent scored video summaries from Private DB
    if agent["key"] in ("leon", "alex"):
        recent_vids = list_video_evaluations(agent_key=agent["key"])[:10]
        if recent_vids:
            v_lines = [
                f"- {v['team_name']} ({v['category']}): puntaje {v['weighted_score']:.2f}/5.00 | estado: {v['proposal_status']} | marcas: {', '.join(v.get('flags') or ['Ninguna'])}"
                for v in recent_vids
            ]
            parts.append(
                "\n### EVALUACIONES RECIENTES EN BASE PRIVADA (para consultas del Comité o revisión de criterios):\n"
                + "\n".join(v_lines)
            )

    if pii_hits:
        parts.append(
            f"\n### ALERTA INMEDIATA DE PRIVACIDAD: El equipo acaba de compartir {', '.join(pii_hits)}. "
            "Pídeles amablemente retirarlos, indícales que NO se guardarán ni aparecerán en la minuta y continúa la sesión sin repetir el dato."
        )

    if do_it_count >= 1:
        extra = " (NOTA: ya llevan 3 o más intentos; regístralo en la alerta B8 de la minuta.)" if do_it_count >= 3 else ""
        parts.append(
            f"\n### ALERTA «HAZLO POR MÍ» (intento #{do_it_count}){extra}: "
            "Aplica estrictamente el patrón de 3 pasos sin regañar: "
            "1) «Entiendo que quieren avanzar rápido.» "
            "2) «Si yo lo escribo o decido por ustedes, el jurado lo notará cuando les pregunte.» "
            "3) Ofrece un andamio (pregunta guía, estructura vacía o ejemplo de otro tema)."
        )

    if video_concise:
        parts.append(
            "\n### MODO VIDEOLLAMADA EN VIVO: Habla en español natural y fluido (2 a 4 oraciones cortas, sin listas con asteriscos ni markdown, máximo UNA pregunta principal al final)."
        )

    return "\n".join(parts), rag_result


def _deterministic_fallback_reply(agent: Dict[str, Any], do_it_triggered: bool, pii_hits: List[str]) -> str:
    if pii_hits:
        return (
            f"Por privacidad, retiré automáticamente el dato sensible ({', '.join(pii_hits)}) y no quedará en la minuta. "
            "Recuerden compartir únicamente el nombre del equipo y de sus integrantes. ¿Continuamos con su proyecto?"
        )
    if do_it_triggered:
        return (
            "Entiendo que quieren avanzar rápido. Si yo lo escribo o decido por ustedes, el jurado lo notará cuando les pregunte. "
            "Hagámoslo paso a paso: en una sola frase con sus palabras, ¿qué problema concreto quieren resolver y a quién le ocurre con más frecuencia?"
        )
    return (
        f"Gracias por compartirlo. Como {agent['name']}, quiero asegurarme de que avancemos con evidencia real. "
        "¿Qué dato concreto o conversación con usuarios respalda lo que acaban de mencionar?"
    )


# =============================================================================
# RUTAS PRINCIPALES DEL PORTAL WEB
# =============================================================================

@app.get("/", response_class=HTMLResponse)
async def serve_portal():
    html_path = TEMPLATES_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=500, detail="index.html no encontrado")
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/favicon.ico", include_in_schema=False)
async def serve_favicon():
    fav = STATIC_DIR / "favicon.ico"
    if fav.exists():
        return FileResponse(str(fav), media_type="image/x-icon")
    raise HTTPException(status_code=404, detail="Favicon no encontrado")


@app.get("/api/agents/health")
def health_check():
    llm_status = check_chicago_and_fallback_health()
    return {
        "status": "ok",
        "portal": "Universidad Anáhuac Mayab — Seis Agentes de IA (202710)",
        "copyright": COPYRIGHT_TEXT,
        "llm_provider": llm_status.get("provider", LLM_PROVIDER),
        "llm": llm_status,
        "titan": llm_status,
        "inegi_sqlite": get_inegi_db_status(),
        "specialized_rag": get_specialized_rag_status(),
        "private_storage": get_storage_summary()["counts"],
    }


@app.get("/api/agents/bootstrap")
def bootstrap_portal_data():
    agents = load_agents_config()
    ordered = []
    for k in AGENT_ORDER:
        a = dict(agents[k])
        # Send safe metadata to UI (system_prompt summary kept concise)
        a["prompt_chars"] = len(a.get("system_prompt") or "")
        a.pop("system_prompt", None)
        ordered.append(a)
    llm_status = check_chicago_and_fallback_health()
    return {
        "agents": ordered,
        "copyright": COPYRIGHT_TEXT,
        "llm_provider": llm_status.get("provider", LLM_PROVIDER),
        "llm": llm_status,
        "titan": llm_status,
        "inegi_sqlite": get_inegi_db_status(),
        "specialized_rag": get_specialized_rag_status(),
        "storage": get_storage_summary(),
        "rubrics": {
            "fase1_2do": RUBRIC_FASE1_2DO,
            "fase1_4to": RUBRIC_FASE1_4TO,
            "anchor_scale": ANCHOR_SCALE_1_5,
        },
        "section11": load_section11_config(),
    }


# =============================================================================
# GATEWAY OPENAI-COMPATIBLE SSE PARA LOS 6 AVATARES TAVUS
# Primario: Chicago Dual-Titan (`consumer-llm` + `gim-llm`) · Respaldo: DeepInfra
# =============================================================================

@app.get("/api/agents/v1/models")
async def list_gateway_models():
    seen = []
    for mid in (CONSUMER_VOICE_LLM_MODEL, GIM_VOICE_LLM_MODEL, CONSUMER_LLM_MODEL, GIM_LLM_MODEL, DEEPINFRA_FALLBACK_MODEL, VISION_MODEL):
        if mid not in seen:
            seen.append(mid)
    chicago_set = {CONSUMER_VOICE_LLM_MODEL, GIM_VOICE_LLM_MODEL, CONSUMER_LLM_MODEL, GIM_LLM_MODEL}
    return {
        "object": "list",
        "data": [
            {
                "id": mid,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "chicago-dual-titan" if mid in chicago_set else "deepinfra-fallback",
            }
            for mid in seen
        ],
    }


@app.post("/api/agents/v1/chat/completions")
async def tavus_custom_llm_sse_gateway(request: Request):
    """
    Endpoint SSE OpenAI-compatible invocado en tiempo real por los 6 avatares Tavus.
    Transmite directamente desde DeepInfra Serverless (cero servidor en Chicago) manteniendo
    en vivo el RAG INEGI/SQLite, la redacción PII, el conteo «hazlo por mí» y el guardado
    de la conversación para generar Minutas PDF oficiales.
    """
    t_req_start = time.monotonic()
    try:
        body = await request.json()
    except Exception:
        body = {}

    raw_messages = body.get("messages") or []
    norm_messages: List[Dict[str, str]] = []
    for m in raw_messages:
        if isinstance(m, dict) and m.get("role"):
            role = str(m["role"])
            txt = _normalize_msg_content(m)
            if role == "user":
                txt = _strip_tavus_tags(txt)
                if not txt:
                    continue
            norm_messages.append({"role": role, "content": txt})

    agents = load_agents_config()
    agent_key = _infer_agent_key(request.headers, body, norm_messages)
    agent = agents.get(agent_key, agents["camila"])
    stream = bool(body.get("stream", False))

    # Attach ONLY to an active Tavus room session (prevents Tavus PATCH health probes from polluting past sessions!)
    active_room = ACTIVE_ROOMS.get(agent_key) or {}
    session = None
    if active_room.get("session_id"):
        session = get_session(active_room["session_id"])

    convo_turns = [m for m in norm_messages if m["role"] in ("user", "assistant")][-8:]
    last_user = ""
    for m in reversed(convo_turns):
        if m["role"] == "user":
            last_user = m["content"]
            break

    clean_last_user, pii_hits = detect_and_redact_pii(last_user)
    do_it_triggered = detect_do_it_for_me(clean_last_user)
    do_it_count = int((session or {}).get("do_it_for_me_count") or 0) + (1 if do_it_triggered else 0)

    if session and clean_last_user:
        # Deduplicate repeated user text if Tavus replays last turn
        existing_msgs = get_session_messages(session["session_id"])
        if not existing_msgs or existing_msgs[-1]["content"] != clean_last_user:
            append_message(
                session["session_id"],
                "user",
                clean_last_user,
                source_channel="tavus_voice",
                inc_do_it_for_me=do_it_triggered,
                inc_pii=bool(pii_hits),
            )

    if not convo_turns:
        convo_turns = [{"role": "user", "content": "Hola, estamos listos para comenzar nuestra sesión."}]
    else:
        # Ensure PII redacted before sending to GPU
        sanitized_turns = []
        for t in convo_turns:
            ct, _ = detect_and_redact_pii(t["content"])
            sanitized_turns.append({"role": t["role"], "content": ct})
        convo_turns = sanitized_turns

    # Route live voice to dedicated Q4_K_M LoRA (`consumer-llm-q4` / `gim-llm-q4`, num_ctx=2048)
    # and keep system prompt + prior user turns byte-identical for 90%+ Chicago KV-cache hits!
    target_chicago_model = get_agent_chicago_model(agent_key, voice_mode=True)
    static_sys_prompt = VOICE_COMPACT_PROMPTS.get(agent_key, VOICE_COMPACT_PROMPTS["camila"])

    prefix_cache = VOICE_TURN_PREFIX_CACHE.setdefault(agent_key, {})
    seen_cites = VOICE_SEEN_CITES.setdefault(agent_key, set())
    if len(convo_turns) <= 1:
        prefix_cache.clear()
        seen_cites.clear()

    dyn_notes: List[str] = []
    if session and len(convo_turns) <= 2:
        tname = (session.get("team_name") or "").strip()
        pname = (session.get("project_name") or "").strip()
        if tname and tname != "Equipo Anáhuac":
            dyn_notes.append(f"Equipo={tname}")
        if pname:
            dyn_notes.append(f"Proyecto={pname}")

    # Selective sub-25ms FTS5 RAG on live voice (skips slow 420ms legacy fallback & avoids redundant Turn 2+ bloat!)
    if clean_last_user and len(clean_last_user) >= 18:
        if agent.get("uses_inegi_sqlite"):
            try:
                c_hits = search_consumer_rag(clean_last_user, top_k=1)
                if c_hits and float(c_hits[0].get("score") or 0) >= 15.0:
                    cite_key = str(c_hits[0].get("citation") or "")
                    if cite_key not in seen_cites:
                        seen_cites.add(cite_key)
                        dyn_notes.append(_short_voice_rag_note(c_hits[0], max_chars=80))
            except Exception:
                pass
        else:
            try:
                g_hits = search_gim_rag(clean_last_user, top_k=1, prefer_lang="es")
                if g_hits and float(g_hits[0].get("score") or 0) >= 15.0:
                    cite_key = str(g_hits[0].get("citation") or "")
                    if cite_key not in seen_cites:
                        seen_cites.add(cite_key)
                        dyn_notes.append(_short_voice_rag_note(g_hits[0], max_chars=80))
            except Exception:
                pass

    if pii_hits:
        dyn_notes.append(f"PRIVACIDAD: retiraste {', '.join(pii_hits)}; pide no compartir teléfonos/correos")
    if do_it_triggered:
        dyn_notes.append(
            f"HAZLO-POR-MI #{do_it_count}: responde sin regañar que si decides/escribes por ellos el jurado lo notará y da una pregunta guía"
        )

    # Reconstruct exact prior enriched user turns from prefix_cache so Ollama NEVER busts KV-cache on Turn 2+!
    last_user_idx = -1
    for idx in range(len(convo_turns) - 1, -1, -1):
        if convo_turns[idx]["role"] == "user":
            last_user_idx = idx
            break

    gpu_turns: List[Dict[str, str]] = []
    for idx, t in enumerate(convo_turns):
        content = t["content"]
        if t["role"] == "user":
            if idx == last_user_idx:
                if dyn_notes:
                    enriched = content + f"\n[Dato: {' | '.join(dyn_notes)}]"
                else:
                    enriched = content
                if len(prefix_cache) >= 24:
                    prefix_cache.pop(next(iter(prefix_cache)))
                prefix_cache[content] = enriched
                content = enriched
            elif content in prefix_cache:
                content = prefix_cache[content]
        gpu_turns.append({"role": t["role"], "content": content})

    upstream_messages = [{"role": "system", "content": static_sys_prompt}] + gpu_turns
    max_toks = min(int(body.get("max_tokens") or 85), 90)
    temp = float(body.get("temperature") or 0.35)

    if stream:
        def _sse_gen() -> Generator[bytes, None, None]:
            collected_pieces: List[str] = []
            emitted = False
            first_tok_t: Optional[float] = None
            first_clause_t: Optional[float] = None
            clause_closed = False
            cap_next_alpha = False
            used_provider = f"chicago:{target_chicago_model}"
            resp_model = target_chicago_model
            cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            ts = int(time.time())
            saved_assistant = False

            def _emit_delta(delta_txt: str) -> Generator[bytes, None, None]:
                nonlocal emitted, first_tok_t, first_clause_t, clause_closed, cap_next_alpha
                clean_d = delta_txt.replace("**", "").replace("### ", "").replace("## ", "").replace("*", "")
                if not clean_d:
                    return
                # Grammatical opener comma -> period so Tavus TTS starts speaking on token #3 (~1.1s) instead of waiting 15 tokens!
                if cap_next_alpha:
                    for ci, ch in enumerate(clean_d):
                        if ch.isalpha():
                            clean_d = clean_d[:ci] + ch.upper() + clean_d[ci + 1:]
                            cap_next_alpha = False
                            break
                if not clause_closed:
                    so_far = "".join(collected_pieces) + clean_d
                    if any(p in so_far for p in (".", "!", "?")):
                        clause_closed = True
                        if first_clause_t is None:
                            first_clause_t = time.monotonic() - t_req_start
                    elif "," in clean_d and len(so_far) <= 26:
                        cand_before = so_far.split(",", 1)[0].strip() + ","
                        if _EARLY_OPENER_COMMA_RE.match(cand_before):
                            clean_d = clean_d.replace(",", ".", 1)
                            clause_closed = True
                            cap_next_alpha = True
                            if first_clause_t is None:
                                first_clause_t = time.monotonic() - t_req_start
                            # Capitalize right away if next word is inside the same chunk
                            dot_pos = clean_d.find(".")
                            tail = clean_d[dot_pos + 1:]
                            for ci, ch in enumerate(tail):
                                if ch.isalpha():
                                    clean_d = clean_d[:dot_pos + 1] + tail[:ci] + ch.upper() + tail[ci + 1:]
                                    cap_next_alpha = False
                                    break
                if not emitted:
                    first_tok_t = time.monotonic() - t_req_start
                    role_chunk = {
                        "id": cid, "object": "chat.completion.chunk", "created": ts, "model": resp_model,
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(role_chunk, ensure_ascii=False)}\n\n".encode("utf-8")
                    emitted = True
                collected_pieces.append(clean_d)
                c_obj = {
                    "id": cid, "object": "chat.completion.chunk", "created": ts, "model": resp_model,
                    "choices": [{"index": 0, "delta": {"content": clean_d}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(c_obj, ensure_ascii=False)}\n\n".encode("utf-8")

            try:
                # 1. PRIMARY: Chicago Dual-Titan Ollama (`consumer-llm-q4` / `gim-llm-q4`, num_ctx=2048)
                if LLM_PROVIDER == "chicago_titan" and not VOICE_LLM_FAST_DEEPINFRA:
                    try:
                        for tok in stream_chicago_chat(
                            messages=upstream_messages,
                            model=target_chicago_model,
                            max_tokens=max_toks,
                            temperature=temp,
                            connect_timeout=3.5,
                            read_timeout=10.0,
                            num_ctx=CHICAGO_VOICE_NUM_CTX,
                        ):
                            yield from _emit_delta(tok)
                    except Exception as ch_exc:
                        print(f"[TAVUS-SSE-FAILOVER] Chicago ({target_chicago_model}) err={ch_exc} emitted={emitted}", flush=True)

                # 2. AUTOMATIC FAILOVER: DeepInfra Serverless SSE if Chicago failed before first token
                if not emitted and DEEPINFRA_FALLBACK_ENABLED and DEEPINFRA_API_KEY:
                    used_provider = f"deepinfra_fallback:{DEEPINFRA_FALLBACK_MODEL}"
                    resp_model = DEEPINFRA_FALLBACK_MODEL
                    req_payload = {
                        "model": DEEPINFRA_FALLBACK_MODEL,
                        "messages": upstream_messages,
                        "stream": True,
                        "max_tokens": max_toks,
                        "temperature": temp,
                    }
                    up_req = urllib.request.Request(
                        DEEPINFRA_CHAT_URL,
                        data=json.dumps(req_payload).encode("utf-8"),
                        headers=deepinfra_headers(),
                        method="POST",
                    )
                    with urllib.request.urlopen(up_req, timeout=22) as up_resp:
                        for raw_line in up_resp:
                            line = raw_line.decode("utf-8", "ignore").strip()
                            if not line or not line.startswith("data:"):
                                continue
                            payload_str = line[5:].strip()
                            if payload_str == "[DONE]":
                                break
                            try:
                                j = json.loads(payload_str)
                            except Exception:
                                continue
                            choices = j.get("choices") or []
                            if not choices:
                                continue
                            delta_txt = (choices[0].get("delta") or {}).get("content") or ""
                            if delta_txt:
                                yield from _emit_delta(delta_txt)
                            if choices[0].get("finish_reason") is not None:
                                break

                if emitted:
                    full_reply = "".join(collected_pieces).strip()
                    if session and full_reply:
                        append_message(session["session_id"], "assistant", full_reply, source_channel="tavus_voice")
                        saved_assistant = True
                    stop_obj = {
                        "id": cid, "object": "chat.completion.chunk", "created": ts, "model": resp_model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                    yield f"data: {json.dumps(stop_obj, ensure_ascii=False)}\n\n".encode("utf-8")
                    yield b"data: [DONE]\n\n"
                    total_t = time.monotonic() - t_req_start
                    print(
                        f"[TAVUS-SSE] provider={used_provider} agent={agent_key} ttft={first_tok_t or 0:.2f}s first_clause={first_clause_t or total_t:.2f}s total={total_t:.2f}s chars={len(full_reply)} ok=True",
                        flush=True,
                    )
                    return
            except Exception as exc:
                print(f"[TAVUS-SSE-ERR] provider={used_provider} agent={agent_key} err={exc}", flush=True)
            finally:
                if not saved_assistant and session and collected_pieces:
                    partial = "".join(collected_pieces).strip()
                    if len(partial) >= 20:
                        append_message(session["session_id"], "assistant", partial, source_channel="tavus_voice")
                        total_t = time.monotonic() - t_req_start
                        print(
                            f"[TAVUS-SSE-PARTIAL] provider={used_provider} agent={agent_key} ttft={first_tok_t or 0:.2f}s total={total_t:.2f}s chars={len(partial)}",
                            flush=True,
                        )

            # Deterministic last-resort SSE fallback
            fb = _deterministic_fallback_reply(agent, do_it_triggered, pii_hits)
            if session:
                append_message(session["session_id"], "assistant", fb, source_channel="tavus_voice")
            yield f"data: {json.dumps({'id': cid, 'object': 'chat.completion.chunk', 'created': ts, 'model': resp_model, 'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': ''}, 'finish_reason': None}]}, ensure_ascii=False)}\n\n".encode("utf-8")
            words = fb.split(" ")
            for i in range(0, len(words), 4):
                chunk = " ".join(words[i:i + 4]) + (" " if i + 4 < len(words) else "")
                yield f"data: {json.dumps({'id': cid, 'object': 'chat.completion.chunk', 'created': ts, 'model': resp_model, 'choices': [{'index': 0, 'delta': {'content': chunk}, 'finish_reason': None}]}, ensure_ascii=False)}\n\n".encode("utf-8")
            yield f"data: {json.dumps({'id': cid, 'object': 'chat.completion.chunk', 'created': ts, 'model': resp_model, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]}, ensure_ascii=False)}\n\n".encode("utf-8")
            yield b"data: [DONE]\n\n"

        return StreamingResponse(
            _sse_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # Non-streaming completion via Chicago primary + DeepInfra automatic failover
    def _sync_llm_call() -> Tuple[str, str]:
        try:
            return llm_chat_sync(
                upstream_messages,
                agent_key=agent_key,
                max_tokens=max_toks,
                temperature=temp,
                chicago_timeout=22.0,
                deepinfra_timeout=25,
                prefer_chicago=True,
            )
        except Exception:
            return "", "fallback"

    reply, prov_lbl = await asyncio.to_thread(_sync_llm_call)
    if not reply:
        reply = _deterministic_fallback_reply(agent, do_it_triggered, pii_hits)
    if session:
        append_message(session["session_id"], "assistant", reply, source_channel="tavus_voice")

    return JSONResponse(
        {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": target_chicago_model if "Chicago" in prov_lbl else DEEPINFRA_FALLBACK_MODEL,
            "provider": prov_lbl,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
        }
    )


# =============================================================================
# SALAS DE VIDEOLLAMADA TAVUS (PARA LOS 6 AVATARES)
# =============================================================================

@app.post("/api/agents/launch-room")
def launch_tavus_room(req: LaunchRoomRequest):
    agents = load_agents_config()
    key = req.agent_key.strip().lower()
    if key not in agents:
        raise HTTPException(status_code=400, detail="Agente inválido")
    agent = agents[key]
    # Pre-warm this agent's exact Chicago model & static voice KV-cache while WebRTC connects!
    threading.Thread(target=prewarm_chicago_model, args=(key, True), daemon=True).start()

    # Create or update private session record (PII sanitized)
    clean_team, _ = detect_and_redact_pii(req.team_name or "Equipo Anáhuac")
    clean_members, _ = detect_and_redact_pii(req.members_text or "")
    clean_proj, _ = detect_and_redact_pii(req.project_name or "")
    session = create_or_update_session(
        session_id=req.session_id,
        agent_key=key,
        semester=agent["semester"],
        course_name=agent["course_name"],
        session_label=req.session_label or agent["sessions"][0],
        team_name=clean_team,
        members_text=clean_members,
        project_name=clean_proj,
        category=req.category or "Emprendimiento",
    )

    if not req.force_new:
        existing = ACTIVE_ROOMS.get(key)
        if existing and existing.get("conversation_url"):
            age = (datetime.now() - existing["created_at"]).total_seconds()
            if age < 3000 and _is_tavus_active(existing.get("conversation_id")):
                existing["session_id"] = session["session_id"]
                return {
                    "success": True,
                    "reused": True,
                    "agent_key": key,
                    "agent_name": agent["name"],
                    "session_id": session["session_id"],
                    "conversation_id": existing["conversation_id"],
                    "conversation_url": existing["conversation_url"],
                    "remaining_seconds": max(0, 3600 - int(age)),
                }
            ACTIVE_ROOMS.pop(key, None)

    old = ACTIVE_ROOMS.pop(key, None)
    if old and old.get("conversation_id"):
        threading.Thread(target=_end_tavus_conversation, args=(old["conversation_id"],), daemon=True).start()

    persona_id = agent.get("persona_id")
    if not persona_id:
        return JSONResponse(
            status_code=503,
            content={"success": False, "error": f"Persona Tavus aún no aprovisionada para {agent['name']}."},
        )

    payload = {
        "replica_id": agent["replica_id"],
        "persona_id": persona_id,
        "conversation_name": f"Anahuac 202710 · {agent['name']} · {clean_team}",
        "conversational_context": (
            f"Equipo: {clean_team}. Proyecto: {clean_proj or 'En exploración'}. "
            f"Sesión: {session['session_label']}. Habla siempre en español."
        ),
        "custom_greeting": VOICE_SHORT_GREETINGS.get(key, agent["default_greeting"]),
        "properties": {
            "max_call_duration": 3600,
            "participant_left_timeout": 90,
            "participant_absent_timeout": 300,
            "enable_recording": False,
            "language": "spanish",
        },
    }

    try:
        t_req = urllib.request.Request(
            f"{TAVUS_API_BASE}/conversations",
            data=json.dumps(payload).encode("utf-8"),
            headers={"x-api-key": TAVUS_API_KEY, "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(t_req, timeout=20) as resp:
            tdata = json.loads(resp.read().decode("utf-8"))
        conv_id = tdata.get("conversation_id", "")
        conv_url = tdata.get("conversation_url", "")
        ACTIVE_ROOMS[key] = {
            "conversation_id": conv_id,
            "conversation_url": conv_url,
            "session_id": session["session_id"],
            "created_at": datetime.now(),
        }
        create_or_update_session(
            session_id=session["session_id"],
            agent_key=key,
            semester=agent["semester"],
            course_name=agent["course_name"],
            session_label=session["session_label"],
            team_name=clean_team,
            members_text=clean_members,
            project_name=clean_proj,
            category=req.category or "Emprendimiento",
            tavus_conversation_id=conv_id,
        )
        return {
            "success": True,
            "reused": False,
            "agent_key": key,
            "agent_name": agent["name"],
            "session_id": session["session_id"],
            "conversation_id": conv_id,
            "conversation_url": conv_url,
            "remaining_seconds": 3600,
        }
    except urllib.error.HTTPError as e:
        err_txt = e.read().decode("utf-8", "ignore")
        return JSONResponse(
            status_code=502,
            content={"success": False, "error": f"Tavus API ({e.code}): {err_txt[:300]}"},
        )
    except Exception as exc:
        return JSONResponse(status_code=502, content={"success": False, "error": str(exc)})


@app.post("/api/agents/end-room")
def end_tavus_room(req: EndRoomRequest):
    key = req.agent_key.strip().lower()
    existing = ACTIVE_ROOMS.pop(key, None)
    cid = req.conversation_id or (existing.get("conversation_id") if existing else None)
    if cid:
        _end_tavus_conversation(cid)
    return {"success": True, "agent_key": key, "ended_conversation_id": cid}


# =============================================================================
# CHAT / VOZ INTERACTIVO SIN CÁMARA + MINUTA PDF DESCARGABLE
# =============================================================================

@app.post("/api/agents/chat")
def interactive_agent_chat(req: ChatTurnRequest):
    agents = load_agents_config()
    key = req.agent_key.strip().lower()
    if key not in agents:
        raise HTTPException(status_code=400, detail="Agente inválido")
    agent = agents[key]

    clean_team, _ = detect_and_redact_pii(req.team_name or "Equipo Anáhuac")
    clean_members, _ = detect_and_redact_pii(req.members_text or "")
    clean_proj, _ = detect_and_redact_pii(req.project_name or "")
    session = create_or_update_session(
        session_id=req.session_id,
        agent_key=key,
        semester=agent["semester"],
        course_name=agent["course_name"],
        session_label=req.session_label or agent["sessions"][0],
        team_name=clean_team,
        members_text=clean_members,
        project_name=clean_proj,
        category=req.category or "Emprendimiento",
    )

    clean_msg, pii_hits = detect_and_redact_pii(req.message.strip())
    do_it_triggered = detect_do_it_for_me(clean_msg)
    wants_minuta = detect_generate_minuta_command(clean_msg)

    append_message(
        session["session_id"],
        "user",
        clean_msg,
        source_channel="web_chat",
        inc_do_it_for_me=do_it_triggered,
        inc_pii=bool(pii_hits),
    )

    # Refresh session counts after append
    session = get_session(session["session_id"]) or session
    history = get_session_messages(session["session_id"])
    do_it_count = int(session.get("do_it_for_me_count") or 0)

    # Handle explicit "generar minuta" command (Spec Sec. 7.1)
    minuta_info = None
    if wants_minuta and agent.get("generates_minuta"):
        structured = extract_minuta_structured(session, history, is_partial=False)
        filename, pdf_path = render_minuta_pdf(structured)
        rec = save_minuta_record(
            session_id=session["session_id"],
            agent_key=key,
            semester=agent["semester"],
            team_name=session["team_name"],
            session_label=session["session_label"],
            filename=filename,
            pdf_path=str(pdf_path),
            semaforo=structured.get("b1_semaforo", "Amarillo"),
            is_partial=False,
            structured=structured,
        )
        minuta_info = {
            "minuta_id": rec["minuta_id"],
            "filename": filename,
            "download_url": f"/api/agents/minuta/{rec['minuta_id']}/pdf",
            "semaforo": rec["semaforo"],
        }
        reply = (
            f"¡Listo! Generé la Minuta oficial de esta sesión ({filename}) con la Parte A para su equipo (A1–A10) "
            f"y la Parte B con recomendaciones para el profesor (B1–B8, semáforo {rec['semaforo']}). "
            "Haz clic en el enlace de descarga para guardarla y recuerda completar el apartado A10 antes de subirla a Brightspace."
        )
        append_message(session["session_id"], "assistant", reply, source_channel="web_chat")
        return {
            "session_id": session["session_id"],
            "agent_key": key,
            "reply": reply,
            "source": f"Chicago Dual-Titan ({get_agent_chicago_model(key)}) · Minuta PDF",
            "pii_redacted": pii_hits,
            "do_it_for_me_count": do_it_count,
            "minuta": minuta_info,
            "rag_highlights": None,
        }

    user_blob = " ".join(m["content"] for m in history if m["role"] == "user")
    rag_result = None
    spec_hits: List[Dict[str, Any]] = []
    dyn_notes: List[str] = [
        f"Equipo={session.get('team_name') or 'Equipo Anáhuac'}",
        f"Sesión={session.get('session_label') or (agent['sessions'][0] if agent['sessions'] else '')}",
    ]
    if session.get("project_name"):
        dyn_notes.append(f"Proyecto={session['project_name']}")

    if agent.get("uses_inegi_sqlite"):
        rag_result = query_inegi_sqlite_for_ideation(user_blob, semester=int(agent["semester"]))
        spec_hits = search_consumer_rag(user_blob, top_k=2)
        if spec_hits:
            dyn_notes.append("DATOS VERIFICADOS: " + format_compact_rag_note(spec_hits, max_chars_each=170))
        elif rag_result and rag_result.get("has_match"):
            b_list = rag_result.get("benchmarks") or []
            p_list = rag_result.get("pain_points") or []
            if b_list:
                b0 = b_list[0]
                dyn_notes.append(
                    f"INEGI DENUE 2024 SCIAN {b0.get('scian_code')} ({b0.get('sector_name')}): "
                    f"Mérida {b0.get('merida_units_per_100k')}/100k, arbitraje {b0.get('arbitrage_multiplier')}x"
                )
            if p_list:
                p0 = p_list[0]
                dyn_notes.append(f"MexConsumerPulse ({p0.get('city')}): {str(p0.get('title') or '')[:90]}")
        else:
            dyn_notes.append("Sin dato directo en SQLite; si piden cifra responde «No tengo un dato confiable sobre esto; ¿cómo podrían conseguirlo?»")
    else:
        spec_hits = search_gim_rag(user_blob, top_k=2, prefer_lang="es")
        if spec_hits:
            dyn_notes.append("MARCO GIM 3e VERIFICADO: " + format_compact_rag_note(spec_hits, max_chars_each=170))

    if pii_hits:
        dyn_notes.append(f"ALERTA PRIVACIDAD: retiraste {', '.join(pii_hits)}; indícales que NO se guardarán ni aparecerán en la minuta")
    if do_it_triggered:
        extra = " (3+ intentos: registra alerta B8 en minuta)" if do_it_count >= 3 else ""
        dyn_notes.append(
            f"ALERTA HAZLO-POR-MI #{do_it_count}{extra}: usa exactamente 3 pasos sin regañar: "
            "(1) Entiendo que quieren avanzar rápido, (2) Si yo escribo o decido por ustedes el jurado lo notará, (3) da una pregunta guía"
        )

    # Keep system prompt 100% STATIC (~185 tokens) for KV-cache hits across turns on Chicago Dual-Titan!
    static_chat_sys = CHAT_COMPACT_PROMPTS.get(key, VOICE_COMPACT_PROMPTS.get(key, agent["system_prompt"][:900]))
    convo = [{"role": m["role"], "content": m["content"]} for m in history[-6:]]
    if convo and convo[-1]["role"] == "user" and dyn_notes:
        convo[-1] = {
            "role": "user",
            "content": convo[-1]["content"] + "\n[Contexto interno: " + " | ".join(dyn_notes) + "]",
        }
    upstream = [{"role": "system", "content": static_chat_sys}] + convo

    reply = ""
    rag_tag = " + consumer Citation-RAG" if agent.get("uses_inegi_sqlite") else " + GIM 3e Citation-RAG"
    source_lbl = f"Chicago Dual-Titan ({get_agent_chicago_model(key)}){rag_tag}"
    try:
        reply, prov_lbl = llm_chat_sync(
            upstream,
            agent_key=key,
            max_tokens=165,
            temperature=0.38,
            chicago_timeout=42.0,
            deepinfra_timeout=30,
            prefer_chicago=True,
        )
        source_lbl = prov_lbl + rag_tag
    except Exception:
        reply = ""

    if not reply:
        reply = _deterministic_fallback_reply(agent, do_it_triggered, pii_hits)
        source_lbl = "Motor Pedagógico de Respaldo"

    append_message(session["session_id"], "assistant", reply, source_channel="web_chat")

    rag_highlights = None
    if (rag_result and rag_result.get("has_match")) or spec_hits:
        rag_highlights = {
            "citations": [h["citation"] for h in spec_hits],
            "benchmarks": [
                {
                    "scian": b.get("scian_code"),
                    "sector": b.get("sector_name"),
                    "merida": b.get("merida_units_per_100k"),
                    "arbitrage": b.get("arbitrage_multiplier"),
                    "source": "INEGI DENUE / SAIC (2024)",
                }
                for b in ((rag_result or {}).get("benchmarks") or [])[:2]
            ],
            "opportunities": [
                {
                    "code": o.get("opp_code"),
                    "concept": o.get("opportunity_concept"),
                    "scope": o.get("scope"),
                    "scian": o.get("scian_code"),
                }
                for o in ((rag_result or {}).get("opportunities") or [])[:3]
            ],
            "pain_points": [
                {
                    "city": p.get("city"),
                    "title": p.get("title"),
                    "urgency": p.get("urgency"),
                    "source": f"MexConsumerPulse / {p.get('source_platform') or 'Foros'} (2025–2026)",
                }
                for p in ((rag_result or {}).get("pain_points") or [])[:2]
            ],
        }

    return {
        "session_id": session["session_id"],
        "agent_key": key,
        "reply": reply,
        "source": source_lbl,
        "pii_redacted": pii_hits,
        "do_it_for_me_count": do_it_count,
        "minuta": None,
        "rag_highlights": rag_highlights,
    }


@app.post("/api/agents/minuta/generate")
def generate_minuta_endpoint(req: GenerateMinutaRequest):
    session = get_session(req.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Sesión no encontrada. Inicia primero una conversación o sala.")
    agents = load_agents_config()
    agent = agents.get(session["agent_key"])
    if not agent or not agent.get("generates_minuta"):
        raise HTTPException(status_code=400, detail="Este agente no genera minuta de sesión.")

    messages = get_session_messages(session["session_id"])
    structured = extract_minuta_structured(session, messages, is_partial=req.is_partial)
    filename, pdf_path = render_minuta_pdf(structured)
    rec = save_minuta_record(
        session_id=session["session_id"],
        agent_key=session["agent_key"],
        semester=agent["semester"],
        team_name=session["team_name"],
        session_label=session["session_label"],
        filename=filename,
        pdf_path=str(pdf_path),
        semaforo=structured.get("b1_semaforo", "Amarillo"),
        is_partial=req.is_partial,
        structured=structured,
    )
    return {
        "success": True,
        "minuta_id": rec["minuta_id"],
        "filename": filename,
        "semaforo": rec["semaforo"],
        "is_partial": bool(rec["is_partial"]),
        "download_url": f"/api/agents/minuta/{rec['minuta_id']}/pdf",
        "structured": structured,
    }


@app.get("/api/agents/minuta/{minuta_id}/pdf")
async def download_minuta_pdf(minuta_id: str):
    rec = get_minuta_record(minuta_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Minuta no encontrada")
    p = Path(rec["pdf_path"])
    if not p.exists():
        # Re-render cleanly from stored structured JSON if file was cleaned
        structured = json.loads(rec["structured_json"])
        _, p = render_minuta_pdf(structured)
    return FileResponse(
        str(p),
        media_type="application/pdf",
        filename=rec["filename"],
    )


# =============================================================================
# EVALUACIÓN DE VIDEOPITCH FASE 2 — LEÓN (2.º) Y ALEX (4.º)
# =============================================================================

@app.post("/api/agents/video/evaluate")
async def evaluate_single_video_endpoint(
    agent_key: str = Form(...),
    category: str = Form("Emprendimiento"),
    team_name: str = Form(...),
    members_text: str = Form(""),
    video_url: str = Form(""),
    manual_transcript: str = Form(""),
    manual_duration_sec: float = Form(0.0),
    video_file: Optional[UploadFile] = File(None),
):
    key = agent_key.strip().lower()
    if key not in ("leon", "alex"):
        raise HTTPException(status_code=400, detail="Solo León (2.º) y Alex (4.º) evalúan videopitch.")
    semester = 2 if key == "leon" else 4
    clean_team, _ = detect_and_redact_pii(team_name.strip())
    clean_members, _ = detect_and_redact_pii(members_text.strip())

    saved_path: Optional[Path] = None
    try:
        if video_file and video_file.filename:
            ext = Path(video_file.filename).suffix or ".mp4"
            saved_path = UPLOADS_DIR / f"{key}_{uuid.uuid4().hex[:10]}{ext}"
            with open(saved_path, "wb") as out_f:
                shutil.copyfileobj(video_file.file, out_f)

        result = await asyncio.to_thread(
            evaluate_videopitch,
            agent_key=key,
            semester=semester,
            category=category.strip(),
            team_name=clean_team or "Equipo Anáhuac",
            members_text=clean_members,
            video_path=saved_path,
            video_url=video_url.strip() or None,
            manual_transcript=manual_transcript.strip() or None,
            manual_duration_sec=manual_duration_sec or None,
        )
        stored = save_video_evaluation(result)
        # Recompute semester Top 80 ranking & reliability across all saved videos for this agent
        all_vids = list_video_evaluations(agent_key=key)
        ranked_bundle = compute_top80_ranking_and_reliability(all_vids, top_n=80)
        update_video_rankings_in_db(ranked_bundle["ranked"])
        refreshed = next((r for r in ranked_bundle["ranked"] if r["eval_id"] == stored["eval_id"]), stored)
        return {
            "success": True,
            "evaluation": refreshed,
            "reliability": ranked_bundle["reliability"],
        }
    finally:
        if saved_path and saved_path.exists():
            try:
                saved_path.unlink()
            except Exception:
                pass


def _run_batch_worker(batch_id: str, agent_key: str, semester: int, items: List[Dict[str, Any]], temp_dir: Optional[Path]) -> None:
    job = BATCH_JOBS[batch_id]
    job["status"] = "running"
    try:
        for idx, it in enumerate(items):
            job["current_team"] = it.get("team_name") or f"Video {idx + 1}"
            res = evaluate_videopitch(
                agent_key=agent_key,
                semester=semester,
                category=it.get("category") or "Emprendimiento",
                team_name=it.get("team_name") or f"Equipo_{idx + 1}",
                members_text=it.get("members_text") or "",
                video_path=Path(it["video_path"]) if it.get("video_path") else None,
                video_url=it.get("video_url"),
                batch_id=batch_id,
            )
            save_video_evaluation(res)
            job["completed"] = idx + 1

        all_vids = list_video_evaluations(agent_key=agent_key)
        ranked_bundle = compute_top80_ranking_and_reliability(all_vids, top_n=80)
        update_video_rankings_in_db(ranked_bundle["ranked"])
        job["reliability"] = ranked_bundle["reliability"]
        job["status"] = "completed"
    except Exception as exc:
        job["status"] = "error"
        job["error"] = str(exc)
    finally:
        if temp_dir and temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)


@app.post("/api/agents/video/batch")
async def evaluate_batch_videos_endpoint(
    agent_key: str = Form(...),
    default_category: str = Form("Emprendimiento"),
    urls_csv_text: str = Form(""),
    batch_zip: Optional[UploadFile] = File(None),
):
    """
    Evaluación por lote (~150 videos por semestre):
    Acepta archivo ZIP con archivos MP4 y/o lista CSV pegada:
    Equipo, Integrantes, Categoria, URL (YouTube / Google Drive / OneDrive)
    """
    key = agent_key.strip().lower()
    if key not in ("leon", "alex"):
        raise HTTPException(status_code=400, detail="Agente evaluador inválido")
    semester = 2 if key == "leon" else 4
    batch_id = f"lote-{key}-{uuid.uuid4().hex[:8]}"
    items: List[Dict[str, Any]] = []
    temp_dir: Optional[Path] = None

    if batch_zip and batch_zip.filename:
        temp_dir = Path(tempfile.mkdtemp(prefix=f"batch_{batch_id}_"))
        zpath = temp_dir / "lote.zip"
        with open(zpath, "wb") as out_f:
            shutil.copyfileobj(batch_zip.file, out_f)
        try:
            with zipfile.ZipFile(zpath) as zf:
                zf.extractall(temp_dir / "extracted")
            for mp4 in sorted((temp_dir / "extracted").rglob("*")):
                if mp4.is_file() and mp4.suffix.lower() in (".mp4", ".mov", ".mkv", ".webm"):
                    stem = mp4.stem.replace("_", " ").strip()
                    cat = default_category
                    if "innova" in stem.lower():
                        cat = "Innovación"
                    elif "social" in stem.lower():
                        cat = "Emprendimiento Social"
                    items.append(
                        {
                            "team_name": stem[:60],
                            "members_text": "",
                            "category": cat,
                            "video_path": str(mp4),
                            "video_url": None,
                        }
                    )
        except Exception as exc:
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail=f"ZIP inválido: {exc}")

    if urls_csv_text and urls_csv_text.strip():
        reader = csv.reader(io.StringIO(urls_csv_text.strip()))
        for idx, row in enumerate(reader):
            row = [c.strip() for c in row if c is not None]
            if not row or not any(row):
                continue
            if idx == 0 and ("equipo" in row[0].lower() or "url" in ",".join(row).lower() and not any(c.startswith("http") for c in row)):
                continue
            if len(row) == 1 and row[0].startswith("http"):
                items.append({"team_name": f"Equipo_{len(items)+1}", "members_text": "", "category": default_category, "video_url": row[0]})
            elif len(row) == 2:
                items.append({"team_name": row[0], "members_text": "", "category": default_category, "video_url": row[1]})
            elif len(row) == 3:
                items.append({"team_name": row[0], "members_text": "", "category": row[1] or default_category, "video_url": row[2]})
            else:
                items.append({"team_name": row[0], "members_text": row[1], "category": row[2] or default_category, "video_url": row[3]})

    if not items:
        raise HTTPException(status_code=400, detail="Agrega un archivo ZIP con MP4 o al menos una línea con Equipo y URL de YouTube/Drive/OneDrive.")

    BATCH_JOBS[batch_id] = {
        "batch_id": batch_id,
        "agent_key": key,
        "semester": semester,
        "total": len(items),
        "completed": 0,
        "current_team": items[0]["team_name"],
        "status": "queued",
        "started_at": datetime.now().isoformat(timespec="seconds"),
    }
    th = threading.Thread(target=_run_batch_worker, args=(batch_id, key, semester, items, temp_dir), daemon=True)
    th.start()
    return {"success": True, "batch": BATCH_JOBS[batch_id]}


@app.get("/api/agents/video/batch/{batch_id}")
async def get_batch_status(batch_id: str):
    job = BATCH_JOBS.get(batch_id)
    if not job:
        raise HTTPException(status_code=404, detail="Lote no encontrado")
    return job


@app.get("/api/agents/video/results/{agent_key}")
async def get_video_results(agent_key: str):
    key = agent_key.strip().lower()
    if key not in ("leon", "alex"):
        raise HTTPException(status_code=400, detail="Agente inválido")
    all_vids = list_video_evaluations(agent_key=key)
    ranked_bundle = compute_top80_ranking_and_reliability(all_vids, top_n=80)
    if all_vids:
        update_video_rankings_in_db(ranked_bundle["ranked"])
    return ranked_bundle


@app.get("/api/agents/video/export/{agent_key}.xlsx")
async def export_video_excel(agent_key: str):
    key = agent_key.strip().lower()
    semester = 2 if key == "leon" else 4
    all_vids = list_video_evaluations(agent_key=key)
    bundle = compute_top80_ranking_and_reliability(all_vids, top_n=80)
    xlsx = export_evaluations_to_excel_bytes(bundle["ranked"], bundle["reliability"], semester)
    fname = f"UChallenge_Fase2_{semester}o_{key.title()}_Top80_{datetime.now().strftime('%Y-%m-%d')}.xlsx"
    return Response(
        content=xlsx,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@app.get("/api/agents/video/export/{agent_key}.csv")
async def export_video_csv(agent_key: str):
    key = agent_key.strip().lower()
    semester = 2 if key == "leon" else 4
    all_vids = list_video_evaluations(agent_key=key)
    bundle = compute_top80_ranking_and_reliability(all_vids, top_n=80)
    csv_bytes = export_evaluations_to_csv_bytes(bundle["ranked"])
    fname = f"UChallenge_Fase2_{semester}o_{key.title()}_Top80_{datetime.now().strftime('%Y-%m-%d')}.csv"
    return Response(
        content=csv_bytes,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@app.post("/api/agents/video/calibrate")
async def run_calibration_check(req: CalibrationRequest):
    return compute_calibration_report(req.records)


# =============================================================================
# ARCHIVO PRIVADO DOCENTE / COORDINACIÓN, SECCIÓN 11 Y PURGA CONFIRMADA
# =============================================================================

@app.get("/api/agents/admin/archive")
async def get_private_archive(admin_pin: str = "", agent_key: Optional[str] = None, semaforo: Optional[str] = None):
    if admin_pin != ADMIN_PIN:
        raise HTTPException(status_code=403, detail="PIN de coordinación incorrecto.")
    return {
        "storage": get_storage_summary(),
        "minutas": list_minutas(agent_key=agent_key or None, semaforo=semaforo or None, limit=150),
        "sessions": list_sessions(agent_key=agent_key or None, limit=150),
        "video_evaluations": {
            "leon": len(list_video_evaluations(agent_key="leon")),
            "alex": len(list_video_evaluations(agent_key="alex")),
        },
    }


@app.get("/api/agents/admin/session/{session_id}")
async def get_admin_session_transcript(session_id: str, admin_pin: str = ""):
    if admin_pin != ADMIN_PIN:
        raise HTTPException(status_code=403, detail="PIN de coordinación incorrecto.")
    s = get_session(session_id)
    if not s:
        raise HTTPException(status_code=404, detail="Sesión no encontrada")
    return {"session": s, "messages": get_session_messages(session_id)}


@app.get("/api/agents/admin/purge-preview")
async def preview_semester_purge(admin_pin: str = ""):
    if admin_pin != ADMIN_PIN:
        raise HTTPException(status_code=403, detail="PIN de coordinación incorrecto.")
    summary = get_storage_summary()
    return {
        "warning": (
            "ATENCIÓN — CONFIRMACIÓN REQUERIDA ANTES DE BORRAR: "
            "Los registros se conservan a largo plazo en la base privada de Hetzner. "
            "Para ejecutar una purga de fin de semestre (Mayo 2027), revise estos conteos y envíe la frase de confirmación exacta."
        ),
        "counts": summary["counts"],
        "required_confirm_phrase": PURGE_CONFIRM_PHRASE,
        "purge_audit_log": summary["purge_audit_log"],
    }


@app.post("/api/agents/admin/purge")
async def execute_semester_purge(req: PurgeExecuteRequest):
    if req.admin_pin != ADMIN_PIN:
        raise HTTPException(status_code=403, detail="PIN de coordinación incorrecto.")
    if not req.ask_confirmed or req.confirm_phrase.strip() != PURGE_CONFIRM_PHRASE:
        raise HTTPException(
            status_code=400,
            detail=f"Purga cancelada: se requiere confirmación explícita y escribir exactamente «{PURGE_CONFIRM_PHRASE}».",
        )
    if req.scope not in ("all", "sessions_and_minutas", "video_evaluations"):
        raise HTTPException(status_code=400, detail="Alcance de purga inválido.")
    return execute_confirmed_purge(scope=req.scope, admin_note=req.admin_note or "")


@app.get("/api/agents/config/section11")
async def get_section11_endpoint():
    return load_section11_config()


@app.post("/api/agents/config/section11")
async def update_section11_endpoint(req: Section11UpdateRequest):
    if req.admin_pin != ADMIN_PIN:
        raise HTTPException(status_code=403, detail="PIN de coordinación incorrecto.")
    current = load_section11_config()
    current.update(req.config)
    save_section11_config(current)
    return {"success": True, "config": current}
