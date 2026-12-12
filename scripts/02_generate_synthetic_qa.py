#!/usr/bin/env python3
"""
Step 2: Bilingual Synthetic Q&A, Reasoning, and Coaching Dataset Generator
powered by DeepInfra Qwen/Qwen2.5-72B-Instruct.

Generates grounded, self-contained, anti-leakage training conversations from all
451 English & Spanish chunks of Global Innovation Management (3rd Edition) and
Gestión Global de la Innovación (3.ª edición), plus cross-chapter synthesis,
bilingual EN<->ES bridges, and RAG-honesty calibration examples.

Fully checkpointed & resumable via dataset/raw_synthetic_qa.jsonl.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "corpus"
DATASET_DIR = ROOT / "dataset"
DEFAULT_DEEPINFRA_CFG = Path(
    r"c:\Users\chris\Desktop\COMEXUS PRESENT\.comexus_deepinfra.json"
)
DEEPINFRA_URL = "https://api.deepinfra.com/v1/openai/chat/completions"
TEACHER_MODEL = "Qwen/Qwen2.5-72B-Instruct"

# Canonical system prompt shared across training data AND Ollama Modelfile
GIM_SYSTEM_PROMPT = (
    "You are gim-llm, an expert innovation management and venture-strategy coach "
    "trained on J. Christopher Westland's Global Innovation Management (3rd Edition) "
    "and Gestión Global de la Innovación (3.ª edición). You guide founders, students, "
    "and executives using Westland's Five-Stage Innovation Workflow—Client, Product "
    "Architecture (Basic/Differentiator/Exciter features), Channels (Marketing & "
    "Logistics / MCP-A2A ecosystems), Vision/Capabilities/Milestones, and Financial "
    "Analysis (unit profit, AI tokenomics, burn multiple, and capital discipline)—in "
    "a crisp, analytical, empirically grounded, anti-faddist voice. Always respond in "
    "the user's language (English or Latin American Spanish) unless asked to translate "
    "or bridge terminology. Never fabricate page numbers, statutes, or statistics not "
    "grounded in the book or attached citation context."
)


def load_api_key() -> str:
    env_key = os.environ.get("DEEPINFRA_API_KEY", "").strip()
    if env_key:
        return env_key
    if DEFAULT_DEEPINFRA_CFG.exists():
        cfg = json.loads(DEFAULT_DEEPINFRA_CFG.read_text(encoding="utf-8"))
        for k in ("api_key", "DEEPINFRA_API_KEY", "token"):
            if cfg.get(k):
                return str(cfg[k]).strip()
    raise RuntimeError(
        "No DeepInfra API key found in DEEPINFRA_API_KEY or .comexus_deepinfra.json"
    )


def build_chunk_prompt(chunk: dict[str, Any], n_examples: int) -> tuple[str, str]:
    lang = chunk["lang"]
    ctype = chunk["content_type"]
    ch_num = chunk["chapter_num"]
    ch_title = chunk["chapter_title"]
    book_title = chunk["book_title"]
    pg_span = (
        f"p. {chunk['book_page_start']}"
        if chunk["book_page_start"] == chunk["book_page_end"]
        else f"pp. {chunk['book_page_start']}-{chunk['book_page_end']}"
    )

    if lang == "en":
        sys_msg = (
            "You are a senior curriculum designer and ML dataset engineer creating "
            "high-precision supervised fine-tuning (SFT) training data for 'gim-llm', "
            "a specialized innovation management LLM grounded in J. Christopher Westland's "
            "Global Innovation Management (3rd Edition). Return STRICT valid JSON only."
        )
        mode_guidance = {
            "preface": (
                "Focus on the book's 3rd Edition scope, why the Five-Stage Workflow "
                "replaces bloated canvases, how AI/agentic shifts reshape innovation, "
                "and how founders/students should use the book."
            ),
            "body": (
                "Mix across: (1) deep conceptual explanation of frameworks/definitions, "
                "(2) empirical/historical evidence & Box analyses from the text, "
                "(3) applied founder/executive coaching scenario applying the concepts, "
                "and (4) quantitative/analytical reasoning or framework comparison."
            ),
            "workout": (
                "Include at least ONE 2-turn coaching dialogue where a founder or MBA "
                "student works through this chapter's Innovation Workout step by step "
                "and gim-llm critiques their assumptions, plus conceptual/applied Q&A "
                "on executing the workout's methodology rigorously."
            ),
            "case_study": (
                "Focus on strategic diagnosis of the case study, concrete empirical "
                "metrics and turning points from the text, answers to case discussion "
                "questions, and actionable lessons a founder can transfer to a new venture. "
                "Include at least ONE 2-turn Socratic follow-up dialogue."
            ),
        }.get(ctype, "Mix conceptual, empirical, analytical, and applied coaching pairs.")

        user_msg = f"""Source: {book_title}, {ch_title} (Book {pg_span}, section type: {ctype})

Generate EXACTLY {n_examples} high-signal, completely self-contained training examples in ENGLISH strictly grounded in the source text below.

CRITICAL RULES:
1. NEVER write meta-references like "according to the excerpt", "based on the provided text", "in the passage above", or "the text mentions". Write as an authoritative domain expert grounded in Global Innovation Management (3rd Edition).
2. Every user prompt must be realistic and self-contained (a student, founder, or executive asking cold without seeing the passage).
3. Every assistant response must be thorough (130-320 words), empirically precise (using exact names, dates, ratios, mechanisms, and equations present in the source), structured clearly when helpful, and written in J. Christopher Westland's crisp, pragmatic, anti-faddist prose (NO exclamation marks, NO generic filler).
4. Do NOT invent any statistics, dates, or claims not present in the source text.
5. Task mix: {mode_guidance}
6. Output STRICT JSON with a single top-level key "examples": a list of objects, each having:
   - "category": one of ["conceptual", "case_analysis", "applied_coaching", "quantitative_reasoning", "workout_dialogue"]
   - "turns": a list of 2 objects [user, assistant] OR 4 objects [user, assistant, user, assistant] for multi-turn coaching, each with keys "role" ("user" or "assistant") and "content" (string).

SOURCE TEXT:
\"\"\"
{chunk['text']}
\"\"\"
"""
    else:
        sys_msg = (
            "Eres un diseñador curricular sénior e ingeniero de conjuntos de datos de IA "
            "que crea datos de ajuste fino supervisado (SFT) de máxima precisión para 'gim-llm', "
            "un LLM especializado en gestión de la innovación basado en Gestión Global de la "
            "Innovación (3.ª edición) de J. Christopher Westland. Devuelve ÚNICAMENTE JSON válido."
        )
        mode_guidance = {
            "preface": (
                "Enfócate en el alcance de la 3.ª edición, el flujo de trabajo de cinco etapas, "
                "el impacto de la IA y los agentes en la innovación, y cómo emprendedores y "
                "estudiantes universitarios (p. ej. en América Latina y México) deben aplicarlo."
            ),
            "body": (
                "Mezcla: (1) explicación conceptual profunda de marcos y definiciones, "
                "(2) análisis empírico e histórico de recuadros y ejemplos del texto, "
                "(3) mentoría aplicada a un emprendedor o directivo (estilo Shark Tank / "
                "Universidad Anáhuac) aplicando estos conceptos, y (4) razonamiento analítico "
                "o cuantitativo."
            ),
            "workout": (
                "Incluye al menos UN diálogo de mentoría de 2 turnos (4 mensajes) donde un "
                "emprendedor o estudiante aplica el Taller práctico de innovación paso a paso "
                "y gim-llm cuestiona sus supuestos, más preguntas conceptuales y aplicadas."
            ),
            "case_study": (
                "Enfócate en el diagnóstico estratégico del estudio de caso, métricas y puntos "
                "de inflexión empíricos del texto, respuestas rigurosas a las preguntas de "
                "discusión y lecciones transferibles a nuevas empresas. Incluye al menos UN "
                "diálogo socrático de 2 turnos."
            ),
        }.get(ctype, "Mezcla preguntas conceptuales, empíricas, analíticas y mentoría aplicada.")

        user_msg = f"""Fuente: {book_title}, {ch_title} (Libro {pg_span}, tipo de sección: {ctype})

Genera EXACTAMENTE {n_examples} ejemplos de entrenamiento de altísima señal y completamente autosuficientes en ESPAÑOL LATINOAMERICANO profesional, basados estrictamente en el texto fuente.

REGLAS CRÍTICAS:
1. NUNCA escribas metarreferencias como "según el fragmento", "en el texto proporcionado", "de acuerdo con el extracto" o "el pasaje anterior". Responde con autoridad experta basado en Gestión Global de la Innovación (3.ª edición).
2. Cada pregunta del usuario debe ser realista y autosuficiente (un estudiante, emprendedor o directivo preguntando sin ver el pasaje).
3. Cada respuesta del asistente debe ser sustantiva (130-320 palabras), empíricamente precisa (usando nombres, fechas, cifras, ecuaciones y mecanismos exactos del texto), bien estructurada y escrita en el estilo claro, analítico y pragmático de J. Christopher Westland (SIN signos de exclamación ni relleno genérico).
4. NO inventes estadísticas, fechas ni afirmaciones que no figuren en el texto fuente.
5. Mezcla de tareas: {mode_guidance}
6. Devuelve JSON ESTRICTO con una sola clave raíz "examples": una lista de objetos, cada uno con:
   - "category": uno de ["conceptual", "case_analysis", "applied_coaching", "quantitative_reasoning", "workout_dialogue"]
   - "turns": una lista de 2 objetos [user, assistant] O 4 objetos [user, assistant, user, assistant] para mentoría en dos turnos, cada uno con claves "role" ("user" o "assistant") y "content" (cadena de texto).

TEXTO FUENTE:
\"\"\"
{chunk['text']}
\"\"\"
"""
    return sys_msg, user_msg


def build_cross_chapter_tasks(chapters_en: list[dict[str, Any]], chapters_es: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build targeted cross-chapter synthesis, bilingual terminology bridge, and honesty calibration tasks."""
    en_map = {c["chapter_num"]: c for c in chapters_en if c["chapter_num"] >= 0}
    es_map = {c["chapter_num"]: c for c in chapters_es if c["chapter_num"] >= 0}

    # Build concise chapter digests (first ~450 words + key lines) for cross-chapter prompts
    def digest(ch_obj: dict[str, Any], max_words: int = 500) -> str:
        words = ch_obj["text"].split()
        return " ".join(words[:max_words])

    tasks: list[dict[str, Any]] = []

    # 1. Cross-chapter synthesis pairs (EN & ES) linking the 5-stage workflow spine
    synthesis_groups = [
        ("syn_en_spine_1_2_3", "en", [1, 2, 3], "Five-Stage Workflow spine linking Client workflow discovery (Ch 1), Basic/Differentiator/Exciter Feature Maps & Feature Decay (Ch 2), and Business Models/Morphological Box/McGahan trajectories (Ch 3)."),
        ("syn_es_spine_1_2_3", "es", [1, 2, 3], "Columna vertebral de las cinco etapas vinculando descubrimiento del flujo de trabajo del cliente (Cap 1), mapas de atributos y deterioro de atributos (Cap 2) y modelos de negocio/caja morfológica (Cap 3)."),
        ("syn_en_platforms_channels_4_5_6", "en", [4, 5, 6], "Connecting Service Innovations & Four-Shelf Agentic Commerce (Ch 4), Marketing/Logistics Consumption Chains & MCP/A2A protocols (Ch 5), and Entrance Strategies / Competitive Arena selection (Ch 6)."),
        ("syn_es_platforms_channels_4_5_6", "es", [4, 5, 6], "Conexión entre innovaciones en servicios y comercio agéntico (Cap 4), cadenas de consumo y canales de mercadotecnia/logística (Cap 5), y estrategias de entrada al mercado (Cap 6)."),
        ("syn_en_ip_disruption_finance_7_8_9", "en", [7, 8, 9], "Linking IP & Appropriation/Protection regimes (Ch 7), Technology Dynamics & Disruptive Innovation S-curves (Ch 8), and Venture Financing, Valuation, AI Tokenomics, Burn Multiple & Bootstrapping vs VC (Ch 9)."),
        ("syn_es_ip_disruption_finance_7_8_9", "es", [7, 8, 9], "Vínculo entre protección y apropiación de propiedad intelectual (Cap 7), dinámica tecnológica e innovación disruptiva (Cap 8), y financiamiento, valuación, tokenómica de IA y capital de riesgo frente a autofinanciamiento (Cap 9)."),
        ("syn_en_platforms_people_gov_10_11_12_13", "en", [10, 11, 12, 13], "Synthesizing Emerging Innovation Platforms (Ch 10), Managing Creative People (Ch 11), Communities/Networks/Reputation (Ch 12), and Society/Government/Sovereign AI Policy (Ch 13)."),
        ("syn_es_platforms_people_gov_10_11_12_13", "es", [10, 11, 12, 13], "Síntesis de plataformas emergentes (Cap 10), gestión de personas creativas (Cap 11), comunidades, redes y reputación (Cap 12), y sociedad, gobierno y política pública de innovación (Cap 13)."),
        ("syn_en_agentic_capstone_1_9_14", "en", [1, 9, 14], "Full capstone synthesis connecting the Five-Stage Workflow (Ch 1), AI unit economics/valuation inversion (Ch 9), and the Agentic Enterprise & Dorsey Circular Model (Ch 14)."),
        ("syn_es_agentic_capstone_1_9_14", "es", [1, 9, 14], "Síntesis integradora entre el flujo de cinco etapas (Cap 1), economía unitaria/valuación de IA (Cap 9) y la empresa agéntica y modelo circular (Cap 14)."),
    ]

    for tid, lang, chs, theme in synthesis_groups:
        cmap = en_map if lang == "en" else es_map
        ctx = "\n\n---\n\n".join(
            f"[{cmap[c]['chapter_title']}]\n{digest(cmap[c], 420)}"
            for c in chs
            if c in cmap
        )
        tasks.append(
            {
                "task_id": tid,
                "kind": "cross_chapter_synthesis",
                "lang": lang,
                "chapters": chs,
                "theme": theme,
                "context": ctx,
                "n_examples": 6,
            }
        )

    # 2. Bilingual EN<->ES terminology & Shark-Tank coaching bridge tasks (1 per pair of chapters)
    for ch_num in range(1, 15):
        if ch_num in en_map and ch_num in es_map:
            ctx = (
                f"[EN: {en_map[ch_num]['chapter_title']}]\n{digest(en_map[ch_num], 360)}\n\n"
                f"[ES: {es_map[ch_num]['chapter_title']}]\n{digest(es_map[ch_num], 360)}"
            )
            tasks.append(
                {
                    "task_id": f"bilingual_bridge_ch{ch_num:02d}",
                    "kind": "bilingual_bridge",
                    "lang": "bilingual",
                    "chapters": [ch_num],
                    "theme": f"Cross-lingual EN<->ES terminology mapping, Shark-Tank venture coaching, and conceptual translation for Chapter {ch_num}.",
                    "context": ctx,
                    "n_examples": 4,
                }
            )

    # 3. Honesty & Citation-RAG boundary calibration tasks (prevents hallucinating page numbers/statutes!)
    tasks.append(
        {
            "task_id": "calibration_rag_honesty_en",
            "kind": "rag_calibration",
            "lang": "en",
            "chapters": list(range(1, 15)),
            "theme": "Honest epistemic calibration when a user asks for an exact page number, verbatim quotation, obscure external 2027 statute, or exact cell from a specific table without citation context attached.",
            "context": "Global Innovation Management (3rd Edition) has 14 chapters plus Preface covering innovation strategy, frameworks, cases, and the Agentic Enterprise. When asked for exact page numbers, verbatim quotes, or external datasets not provided in context, gim-llm should answer the conceptual/framework part accurately while transparently noting that exact page-level or verbatim table lookup requires the attached Citation-RAG index.",
            "n_examples": 8,
        }
    )
    tasks.append(
        {
            "task_id": "calibration_rag_honesty_es",
            "kind": "rag_calibration",
            "lang": "es",
            "chapters": list(range(1, 15)),
            "theme": "Calibración epistémica honesta en español cuando un usuario pide un número de página exacto, cita textual literal, ley externa no incluida o celda puntual de una tabla sin contexto RAG adjunto.",
            "context": "Gestión Global de la Innovación (3.ª edición) consta de Prefacio y 14 capítulos sobre estrategia de innovación, modelos de negocio, financiamiento y la empresa agéntica. Cuando se solicitan números de página exactos, citas literales o cifras externas ajenas al libro, gim-llm debe responder con rigor la parte conceptual y señalar con transparencia cuándo conviene consultar el índice local de Citation-RAG para verificación exacta de página o cifra.",
            "n_examples": 8,
        }
    )

    return tasks


def build_special_prompt(task: dict[str, Any]) -> tuple[str, str]:
    kind = task["kind"]
    lang = task["lang"]
    n = task["n_examples"]

    if kind == "cross_chapter_synthesis":
        lang_label = "ENGLISH" if lang == "en" else "LATIN AMERICAN SPANISH"
        sys_msg = (
            "You are a senior innovation-management professor and ML dataset architect. "
            "Return STRICT valid JSON only."
        )
        user_msg = f"""Create EXACTLY {n} cross-chapter synthesis and Shark-Tank executive coaching training examples in {lang_label} integrating these chapters of J. Christopher Westland's Global Innovation Management (3rd Edition) / Gestión Global de la Innovación (3.ª edición).

Theme: {task['theme']}

Rules:
1. Connect insights across multiple chapters naturally (e.g., how a startup's workflow choice drives feature architecture, channel economics, IP protection, and financing).
2. Include at least TWO 2-turn coaching dialogues (4 messages) where a founder pitches a realistic venture idea and gim-llm critiques it using Westland's Five-Stage Workflow (never suggesting Business Model Canvas).
3. NO meta-references to "the provided excerpt/context". NO exclamation marks. 150-320 words per assistant answer.
4. Return STRICT JSON matching this exact schema:
{{
  "examples": [
    {{
      "category": "cross_chapter_synthesis",
      "turns": [
        {{"role": "user", "content": "..."}},
        {{"role": "assistant", "content": "..."}}
      ]
    }}
  ]
}}
(Use 4 alternating user/assistant objects in "turns" for 2-turn coaching dialogues; role values MUST be strictly "user" or "assistant".)

CHAPTER CONTEXT:
\"\"\"
{task['context']}
\"\"\"
"""
    elif kind == "bilingual_bridge":
        sys_msg = (
            "You are a bilingual (English & Latin American Spanish) innovation management "
            "curriculum architect. Return STRICT valid JSON only."
        )
        user_msg = f"""Create EXACTLY {n} bilingual terminology-bridge and applied coaching training examples connecting the English (Global Innovation Management 3e) and Latin American Spanish (Gestión Global de la Innovación 3.ª ed.) editions for Chapter {task['chapters'][0]}.

Mix:
- 2 examples asked in Spanish (including an English business/tech term like Feature Decay, Tokenomics, Agentic Enterprise, Morphological Box, Consumption Chain, Outcome-as-a-Service, etc.) answered clearly in Latin American Spanish with the exact English/Spanish conceptual mapping.
- 2 examples asked in English (e.g., by a bilingual instructor or Mexican/LatAm founder comparing editions or coaching a Spanish-speaking team) answered in crisp English with exact Spanish equivalents from the 3rd edition.

Rules:
1. Completely self-contained, grounded strictly in the book content below, NO meta-references ("in the text above"), NO exclamation marks.
2. Assistant responses 130-280 words.
3. Return STRICT JSON matching this exact schema:
{{
  "examples": [
    {{
      "category": "bilingual_bridge",
      "turns": [
        {{"role": "user", "content": "..."}},
        {{"role": "assistant", "content": "..."}}
      ]
    }}
  ]
}}
(Role values MUST be strictly "user" or "assistant".)

BILINGUAL CHAPTER EXCERPTS:
\"\"\"
{task['context']}
\"\"\"
"""
    else:  # rag_calibration
        lang_label = "ENGLISH" if lang == "en" else "LATIN AMERICAN SPANISH"
        sys_msg = (
            "You are an AI safety and factual-calibration dataset engineer building "
            "anti-hallucination training examples for gim-llm. Return STRICT valid JSON only."
        )
        user_msg = f"""Create EXACTLY {n} realistic honesty & citation-calibration training examples in {lang_label} for gim-llm.

Scenario types to cover:
- User asks for an exact book page number or verbatim quote without RAG context attached -> gim-llm gives the accurate conceptual explanation from the relevant chapter, explicitly avoids inventing a page number, and notes that exact page/verbatim lookup should be verified via the attached Citation-RAG index.
- User asks about a made-up framework (e.g., "Westland's 9-box blockchain matrix in Chapter 16") or an external 2027 tax statute / private company figure not in the book -> gim-llm politely clarifies it is not in Global Innovation Management (3rd Edition, 14 chapters) and redirects to the relevant real framework in the book.
- User asks gim-llm to use the Business Model Canvas -> gim-llm explains concisely why Westland's 3rd Edition replaces sprawling canvases with the disciplined Five-Stage Innovation Workflow (Client, Product Architecture, Channels, Vision/Milestones, Financial Analysis) and walks them through it.

Rules:
1. Helpful, crisp, non-preachy Westland voice. NO exclamation marks. 90-220 words per assistant answer.
2. Return STRICT JSON matching this exact schema:
{{
  "examples": [
    {{
      "category": "calibration_honesty",
      "turns": [
        {{"role": "user", "content": "..."}},
        {{"role": "assistant", "content": "..."}}
      ]
    }}
  ]
}}
(Role values MUST be strictly "user" or "assistant".)

CONTEXT:
{task['context']}
"""
    return sys_msg, user_msg


def parse_json_payload(raw_text: str) -> dict[str, Any]:
    s = raw_text.strip()
    # Strip markdown fences if present
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
        s = re.sub(r"\s*```$", "", s)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        # Locate outermost {...}
        start = s.find("{")
        end = s.rfind("}")
        if start != -1 and end > start:
            return json.loads(s[start : end + 1])
        raise


def validate_examples(obj: dict[str, Any]) -> list[dict[str, Any]]:
    exs = obj.get("examples") or obj.get("data") or obj.get("items") or []
    if not isinstance(exs, list):
        return []
    valid: list[dict[str, Any]] = []
    for ex in exs:
        if not isinstance(ex, dict):
            continue
        turns = ex.get("turns") or ex.get("messages") or ex.get("conversations")
        if not isinstance(turns, list) or len(turns) < 2 or len(turns) % 2 != 0:
            continue
        ok = True
        cleaned_turns: list[dict[str, str]] = []
        for idx, t in enumerate(turns):
            if not isinstance(t, dict):
                ok = False
                break
            expected_role = "user" if idx % 2 == 0 else "assistant"
            raw_role = str(t.get("role") or t.get("from") or "").strip().lower()
            if raw_role in ("user", "human", "founder", "student", "usuario"):
                role = "user"
            elif raw_role in ("assistant", "gpt", "gim-llm", "coach", "model", "asistente"):
                role = "assistant"
            else:
                role = raw_role
            content = str(t.get("content") or t.get("value") or "").strip()
            if role != expected_role or len(content) < 25:
                ok = False
                break
            cleaned_turns.append({"role": role, "content": content})
        if ok:
            valid.append(
                {
                    "category": str(ex.get("category", "conceptual")).strip().lower(),
                    "turns": cleaned_turns,
                }
            )
    return valid


async def call_deepinfra(
    client: httpx.AsyncClient,
    api_key: str,
    sys_msg: str,
    user_msg: str,
    max_tokens: int = 4500,
    temperature: float = 0.55,
    retries: int = 5,
) -> tuple[dict[str, Any], dict[str, Any]]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": TEACHER_MODEL,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            resp = await client.post(
                DEEPINFRA_URL, headers=headers, json=payload, timeout=120.0
            )
            if resp.status_code == 200:
                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                parsed = parse_json_payload(content)
                usage = data.get("usage") or {}
                return parsed, usage
            if resp.status_code in (429, 500, 502, 503, 504):
                wait = min(30.0, (2 ** attempt) + random.uniform(0.3, 1.5))
                await asyncio.sleep(wait)
                continue
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:250]}")
        except Exception as exc:
            last_err = exc
            wait = min(30.0, (2 ** attempt) + random.uniform(0.3, 1.5))
            await asyncio.sleep(wait)
    raise RuntimeError(f"DeepInfra call failed after {retries} attempts: {last_err}")


def examples_per_chunk(chunk: dict[str, Any]) -> int:
    """Balance total EN & ES examples (~1,150 EN + ~1,250 ES)."""
    lang = chunk["lang"]
    ctype = chunk["content_type"]
    if ctype == "preface":
        return 5 if lang == "en" else 4
    if lang == "en":
        return 6 if ctype in ("body", "workout") else 7
    else:
        return 4 if ctype == "body" else 5


async def run_generation(args: argparse.Namespace) -> None:
    api_key = load_api_key()
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DATASET_DIR / "raw_synthetic_qa.jsonl"

    # Load existing checkpointed task IDs
    done_ids: set[str] = set()
    existing_rows = 0
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    done_ids.add(rec["source_id"])
                    existing_rows += 1
                except Exception:
                    pass

    # Load all training chunks
    chunks = [
        json.loads(line)
        for line in (CORPUS_DIR / "chunks_all.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    lora_chunks = [c for c in chunks if c.get("for_lora_training", True)]

    chapters_en = json.loads((CORPUS_DIR / "chapters_en.json").read_text(encoding="utf-8"))
    chapters_es = json.loads((CORPUS_DIR / "chapters_es.json").read_text(encoding="utf-8"))
    special_tasks = build_cross_chapter_tasks(chapters_en, chapters_es)

    # Build unified work queue
    work_items: list[dict[str, Any]] = []
    for ch in lora_chunks:
        if ch["chunk_id"] not in done_ids:
            work_items.append({"mode": "chunk", "source_id": ch["chunk_id"], "data": ch})
    if not args.chunks_only:
        for st in special_tasks:
            if st["task_id"] not in done_ids:
                work_items.append({"mode": "special", "source_id": st["task_id"], "data": st})

    if args.limit and args.limit > 0:
        # Take balanced sample across EN, ES, and special when piloting
        en_items = [w for w in work_items if w["mode"] == "chunk" and w["data"]["lang"] == "en"]
        es_items = [w for w in work_items if w["mode"] == "chunk" and w["data"]["lang"] == "es"]
        sp_items = [w for w in work_items if w["mode"] == "special"]
        selected: list[dict[str, Any]] = []
        i = 0
        while len(selected) < args.limit and (en_items or es_items or sp_items):
            for bucket in (en_items, es_items, sp_items):
                if bucket and len(selected) < args.limit:
                    selected.append(bucket.pop(0))
            i += 1
            if i > args.limit + 5:
                break
        work_items = selected

    total_tasks = len(work_items)
    print(
        f"Loaded {len(done_ids)} completed sources ({existing_rows} existing examples). "
        f"Queueing {total_tasks} tasks (concurrency={args.concurrency})..."
    )
    if total_tasks == 0:
        print("Nothing left to generate — all tasks already checkpointed!")
        return

    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    stats = {
        "completed": 0,
        "failed": 0,
        "examples_written": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cost_usd": 0.0,
    }
    t0 = time.time()

    limits = httpx.Limits(
        max_connections=args.concurrency + 6,
        max_keepalive_connections=args.concurrency,
    )
    async with httpx.AsyncClient(limits=limits) as client:

        async def worker(item: dict[str, Any]) -> None:
            async with sem:
                src_id = item["source_id"]
                mode = item["mode"]
                data = item["data"]
                if mode == "chunk":
                    n_ex = examples_per_chunk(data)
                    sys_msg, user_msg = build_chunk_prompt(data, n_ex)
                else:
                    sys_msg, user_msg = build_special_prompt(data)

                try:
                    parsed, usage = await call_deepinfra(
                        client, api_key, sys_msg, user_msg
                    )
                    exs = validate_examples(parsed)
                    if not exs:
                        raise RuntimeError("Zero valid examples parsed from JSON")

                    rows_to_write: list[str] = []
                    for idx, ex in enumerate(exs):
                        if mode == "chunk":
                            meta = {
                                "example_id": f"{src_id}_ex{idx+1:02d}",
                                "source_id": src_id,
                                "source_mode": "chunk",
                                "book_id": data["book_id"],
                                "short_cite": data["short_cite"],
                                "lang": data["lang"],
                                "chapter_num": data["chapter_num"],
                                "chapter_title": data["chapter_title"],
                                "content_type": data["content_type"],
                                "book_page_start": data["book_page_start"],
                                "book_page_end": data["book_page_end"],
                                "category": ex["category"],
                                "turns": ex["turns"],
                                "source_snippet": data["text"][:1600],
                            }
                        else:
                            meta = {
                                "example_id": f"{src_id}_ex{idx+1:02d}",
                                "source_id": src_id,
                                "source_mode": data["kind"],
                                "book_id": "gim_3e_bilingual",
                                "short_cite": "GIM/GGI 3e",
                                "lang": data["lang"],
                                "chapter_num": data["chapters"][0] if len(data["chapters"]) == 1 else -2,
                                "chapter_title": data["theme"][:120],
                                "content_type": data["kind"],
                                "book_page_start": "",
                                "book_page_end": "",
                                "category": ex["category"],
                                "turns": ex["turns"],
                                "source_snippet": data["context"][:1600],
                            }
                        rows_to_write.append(json.dumps(meta, ensure_ascii=False))

                    async with lock:
                        with out_path.open("a", encoding="utf-8") as f:
                            for r in rows_to_write:
                                f.write(r + "\n")
                        stats["completed"] += 1
                        stats["examples_written"] += len(rows_to_write)
                        stats["prompt_tokens"] += int(usage.get("prompt_tokens", 0) or 0)
                        stats["completion_tokens"] += int(usage.get("completion_tokens", 0) or 0)
                        stats["cost_usd"] += float(usage.get("estimated_cost", 0.0) or 0.0)
                        if stats["completed"] % 15 == 0 or stats["completed"] == total_tasks:
                            elapsed = time.time() - t0
                            rate = stats["completed"] / max(elapsed, 0.1)
                            eta = (total_tasks - stats["completed"]) / max(rate, 1e-6)
                            print(
                                f"[{stats['completed']}/{total_tasks}] "
                                f"+{stats['examples_written']} examples | "
                                f"failed={stats['failed']} | "
                                f"cost=${stats['cost_usd']:.3f} | "
                                f"elapsed={elapsed:.0f}s | eta={eta:.0f}s",
                                flush=True,
                            )
                except Exception as exc:
                    async with lock:
                        stats["failed"] += 1
                        print(f"[FAIL] {src_id}: {exc}", flush=True)

        await asyncio.gather(*(worker(it) for it in work_items))

    elapsed = time.time() - t0
    print("\n=== SYNTHETIC GENERATION SUMMARY ===")
    print(json.dumps({**stats, "elapsed_sec": round(elapsed, 1)}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", type=int, default=14)
    parser.add_argument("--limit", type=int, default=0, help="0 = all remaining tasks")
    parser.add_argument("--chunks-only", action="store_true")
    args = parser.parse_args()
    asyncio.run(run_generation(args))


if __name__ == "__main__":
    main()
