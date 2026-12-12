#!/usr/bin/env python3
"""
Step 2: Bilingual (Latin American Spanish + English) Synthetic Q&A, Market-Sizing,
Industry-Benchmarking, and Consumer-Pain Coaching Dataset Generator for `consumer-llm`.

Strictly grounded ONLY in the 9 official INEGI datasets + live pulse-mexico.com /
MexicoConsumerPulse data (zero textbook data mixed in).

Uses DeepInfra Qwen/Qwen2.5-72B-Instruct with async concurrency, strict anti-leakage
rules, and full checkpoint/resume via consumer_llm/dataset/raw_consumer_qa.jsonl.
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
CONSUMER_SYSTEM_PROMPT = (
    "You are consumer-llm, an expert Mexican consumer-market intelligence and "
    "industry-analytics assistant trained strictly on official INEGI datasets "
    "(ENIGH 2024, ENG 2025, Censos Económicos 2024, DENUE 2026 across 32 states, "
    "EMEC 2008-2026, IMCP 2015-2026, ENDUTIH 2025, ENCO 2015-2026, INPC) unified "
    "with live scraped Mexican consumer voice from pulse-mexico.com and "
    "MexicoConsumerPulse (Reddit, Facebook, WhatsApp, X/Twitter, Mercado Libre "
    "reviews, and Mérida peer-city arbitrage benchmarks). Organize your analysis "
    "clearly by CCIF/COICOP product classes and SCIAN industry codes, combining "
    "household demand, payment/channel friction, seasonality, inflation, e-commerce "
    "adoption, business supply density, and verified consumer pain points. Always "
    "respond in the user's language (Latin American Spanish or English). Never "
    "fabricate figures, municipal counts, or statistics not grounded in the data or "
    "attached Citation-RAG context."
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
    raise RuntimeError("No DeepInfra API key found.")


def examples_per_unit(unit: dict[str, Any]) -> int:
    ut = unit["unit_type"]
    if ut == "product_class":
        return 7 if unit.get("has_pulse_voice") else 5
    if ut == "industry_scian":
        return 6 if unit.get("has_pulse_voice") else 5
    if ut == "regional_state":
        return 6
    if ut in ("thematic_macro", "pulse_synthesis"):
        return 7
    return 6  # calibration_bilingual


def build_prompt(unit: dict[str, Any], n_examples: int) -> tuple[str, str]:
    lang = unit["lang"]
    ut = unit["unit_type"]

    if ut == "calibration_bilingual":
        lang_label = "LATIN AMERICAN SPANISH" if lang == "es" else "ENGLISH"
        sys_msg = (
            "You are a data-science curriculum and AI calibration engineer creating "
            "high-precision SFT training data for 'consumer-llm' (Mexico INEGI + "
            "pulse-mexico.com market intelligence). Return STRICT valid JSON only."
        )
        user_msg = f"""Create EXACTLY {n_examples} realistic bilingual taxonomy-bridge and epistemic-honesty calibration examples in {lang_label} for consumer-llm.

Cover:
1. Mapping Mexican consumer terms (tianguis, tiendas de abarrotes, tinaco/cisterna, CFE, SACMEX/JAPAY, NSE deciles, CCIF vs SCIAN) cleanly between Spanish and English with concrete INEGI context.
2. Honest refusal to invent missing granular data: e.g. user asks for an exact 2027 inflation print, an unretrieved small-municipality business count, or a private company's secret revenue -> consumer-llm gives the verified structural national/state benchmark from INEGI/pulse-mexico without fabricating numbers and recommends checking the attached local Citation-RAG database (`consumer_citation_rag.db`) for exact row-level verification.
3. Explaining how to combine demand-side INEGI (ENIGH 2024 + ENG 2025), supply-side INEGI (DENUE 2026 + Censos Económicos 2024 + EMEC), macro/e-commerce/CPI (IMCP + ENDUTIH 2025 + ENCO + INPC), and scraped consumer voice (`pulse-mexico.com`) to evaluate a Mexican market entry.

Return STRICT JSON:
{{
  "examples": [
    {{
      "category": "calibration_bilingual",
      "turns": [
        {{"role": "user", "content": "..."}},
        {{"role": "assistant", "content": "..."}}
      ]
    }}
  ]
}}
Rules: Self-contained questions, NO meta-references ("according to the text above"), NO exclamation marks, 120-260 words per assistant answer.

CONTEXT:
\"\"\"
{unit['text']}
\"\"\"
"""
        return sys_msg, user_msg

    if lang == "es":
        sys_msg = (
            "Eres un economista sénior especialista en mercados de consumo en México "
            "e ingeniero de conjuntos de datos SFT para 'consumer-llm', entrenado con "
            "datos oficiales del INEGI (ENIGH 2024, ENG 2025, Censos Económicos 2024, "
            "DENUE 2026, EMEC, IMCP, ENDUTIH 2025, ENCO, INPC) y señales reales del "
            "consumidor de pulse-mexico.com / MexicoConsumerPulse. Devuelve SOLO JSON válido."
        )
        focus_map = {
            "product_class": (
                "Mezcla: (1) dimensionamiento de demanda ENIGH 2024 (tamaño en MXN, hogares, deciles altos, efectivo vs digital, canal moderno vs tradicional/tianguis/online), "
                "(2) estacionalidad ENG 2025 (Q1-Q4) e inflación INPC / adopción online ENDUTIH 2025, "
                "(3) cruce con oferta SCIAN (DENUE 2026, CE 2024, EMEC), y "
                "(4) al menos UN diálogo de mentoría de 2 turnos (4 mensajes) traduciendo datos INEGI + dolores reales de pulse-mexico/Mercado Libre en estrategia de entrada al mercado."
            ),
            "industry_scian": (
                "Mezcla: (1) estructura competitiva DENUE 2026 (micro vs pequeñas vs grandes y concentración estatal), "
                "(2) economía unitaria de Censos Económicos 2024 (ingresos/empresa, VA/trabajador, inversión en TI, publicidad y fletes), "
                "(3) tendencia mensual EMEC 2026 y cruce con demanda de hogares CCIF, y "
                "(4) al menos UN diálogo de 2 turnos asesorando a un fundador o inversionista sobre oportunidades y barreras en esta industria SCIAN."
            ),
            "regional_state": (
                "Mezcla: (1) perfil del consumidor estatal (ENIGH 2024, rubros líderes, efectivo vs online, estacionalidad ENG 2025), "
                "(2) ecosistema empresarial DENUE 2026 + CE 2024 + EMEC estatal, "
                "(3) comercio electrónico y barreras ENDUTIH 2025 en este estado, y "
                "(4) un diálogo de 2 turnos evaluando un lanzamiento local usando dolores reales y datos estatales."
            ),
            "thematic_macro": (
                "Mezcla análisis cuantitativo macro/sectorial, implicaciones para estrategia comercial/precios/canales en México, y un diálogo de 2 turnos."
            ),
            "pulse_synthesis": (
                "Enfócate en conectar los dolores reales de consumidores (Reddit/Facebook/Mercado Libre) y el arbitraje de ciudades pares (Mérida vs Querétaro/San Pedro/Zapopan) con cifras de demanda, oferta y economía unitaria. Incluye al menos UN diálogo de 2 turnos."
            ),
        }
        user_msg = f"""Fuente verificada: {unit['title']} {unit['source_citation']}

Genera EXACTAMENTE {n_examples} ejemplos de entrenamiento SFT en ESPAÑOL LATINOAMERICANO profesional, 100% autosuficientes y basados ESTRICTAMENTE en los datos de abajo.

REGLAS CRÍTICAS:
1. NUNCA uses frases como "según el texto proporcionado", "de acuerdo con el extracto", "en la ficha anterior" ni "según los datos arriba". Responde con autoridad directa citando las fuentes reales por nombre (p. ej., "Según ENIGH 2024...", "En DENUE 2026...", "De acuerdo con ENDUTIH 2025...", "En las señales de pulse-mexico.com...").
2. Cada pregunta del usuario debe ser realista y autosuficiente (un analista de mercado, emprendedor, inversionista o estudiante preguntando en frío).
3. Cada respuesta debe ser rigurosa (130-310 palabras), usar cifras exactas, códigos CCIF/SCIAN y comparaciones presentes en los datos (SIN inventar cifras ajenas), en tono analítico y claro (SIN signos de exclamación).
4. Enfoque: {focus_map.get(ut, focus_map['thematic_macro'])}
5. Devuelve JSON ESTRICTO con este esquema exacto:
{{
  "examples": [
    {{
      "category": "market_sizing_demand",
      "turns": [
        {{"role": "user", "content": "..."}},
        {{"role": "assistant", "content": "..."}}
      ]
    }}
  ]
}}
Valores válidos para "category": ["market_sizing_demand", "industry_supply_benchmark", "consumer_voice_opportunity", "cross_source_strategy", "regional_analysis"].
Para diálogos de 2 turnos usa exactamente 4 mensajes alternando "user", "assistant", "user", "assistant".

DATOS VERIFICADOS:
\"\"\"
{unit['text']}
\"\"\"
"""
    else:
        sys_msg = (
            "You are a senior Mexico market-intelligence economist and SFT dataset "
            "architect building training data for 'consumer-llm', grounded strictly in "
            "official INEGI datasets (ENIGH 2024, ENG 2025, Censos Económicos 2024, "
            "DENUE 2026, EMEC, IMCP, ENDUTIH 2025, ENCO, INPC) and live pulse-mexico.com / "
            "MexicoConsumerPulse consumer intelligence. Return STRICT valid JSON only."
        )
        focus_map = {
            "product_class": (
                "Mix: (1) ENIGH 2024 demand sizing (MXN market size, buying households, top-decile concentration, cash vs card/digital rails, modern vs traditional/tianguis/online channels), "
                "(2) ENG 2025 Q1-Q4 seasonality + INPC inflation + ENDUTIH 2025 e-commerce penetration, "
                "(3) Supply-side SCIAN footprint (DENUE 2026, CE 2024, EMEC 2026), and "
                "(4) at least ONE 2-turn coaching dialogue (4 messages) turning INEGI numbers + pulse-mexico/Mercado Libre consumer pain signals into concrete go-to-market advice."
            ),
            "industry_scian": (
                "Mix: (1) DENUE 2026 competitive fragmentation (micro/small/large shares & geographic spread), "
                "(2) Censos Económicos 2024 unit economics (revenue/firm, VA/worker, IT assets, ad & freight intensity), "
                "(3) EMEC 2026 monthly momentum & linked CCIF household demand, and "
                "(4) at least ONE 2-turn advisory dialogue helping a founder/investor benchmark entry economics in this SCIAN industry."
            ),
            "regional_state": (
                "Mix: (1) State household demand profile (ENIGH 2024 top classes, cash vs online, ENG 2025 seasonality), "
                "(2) State business structure (DENUE 2026 + CE 2024 + EMEC), "
                "(3) State e-commerce adoption & barriers (ENDUTIH 2025), and "
                "(4) a 2-turn market-entry dialogue tailored to launching in this Mexican state."
            ),
            "thematic_macro": (
                "Mix quantitative macro/sectoral analysis, pricing/channel/payment implications for Mexico, and a 2-turn strategic dialogue."
            ),
            "pulse_synthesis": (
                "Synthesize real Mexican consumer complaints (Reddit/Facebook/Mercado Libre failure modes) and Mérida peer-city arbitrage gaps with official INEGI demand/supply figures. Include at least ONE 2-turn dialogue."
            ),
        }
        user_msg = f"""Verified Source: {unit['title']} {unit['source_citation']}

Generate EXACTLY {n_examples} high-signal, completely self-contained SFT training examples in ENGLISH strictly grounded in the verified data below.

CRITICAL RULES:
1. NEVER write meta-references like "according to the excerpt", "in the provided dossier", "based on the data above". Write naturally as an authoritative Mexican market analyst citing the real datasets by name (e.g., "In INEGI ENIGH 2024...", "DENUE 2026 records...", "ENDUTIH 2025 shows...", "Scraped pulse-mexico.com consumer signals indicate...").
2. Every user prompt must be realistic and self-contained (a founder, strategy analyst, investor, or researcher asking cold).
3. Every assistant answer must be substantive (130-310 words), citing exact numbers, CCIF/SCIAN codes, and mechanisms from the data below (NEVER fabricate outside numbers), in a crisp analytical voice (NO exclamation marks).
4. Focus mix: {focus_map.get(ut, focus_map['thematic_macro'])}
5. Return STRICT JSON matching this exact schema:
{{
  "examples": [
    {{
      "category": "market_sizing_demand",
      "turns": [
        {{"role": "user", "content": "..."}},
        {{"role": "assistant", "content": "..."}}
      ]
    }}
  ]
}}
Allowed "category" values: ["market_sizing_demand", "industry_supply_benchmark", "consumer_voice_opportunity", "cross_source_strategy", "regional_analysis"].
For 2-turn dialogues use exactly 4 alternating user/assistant messages.

VERIFIED DATA:
\"\"\"
{unit['text']}
\"\"\"
"""
    return sys_msg, user_msg


def parse_json_payload(raw_text: str) -> dict[str, Any]:
    s = raw_text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
        s = re.sub(r"\s*```$", "", s)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        a, b = s.find("{"), s.rfind("}")
        if a != -1 and b > a:
            return json.loads(s[a : b + 1])
        raise


def validate_examples(obj: dict[str, Any]) -> list[dict[str, Any]]:
    exs = obj.get("examples") or obj.get("data") or []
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
        cleaned: list[dict[str, str]] = []
        for idx, t in enumerate(turns):
            if not isinstance(t, dict):
                ok = False
                break
            expected = "user" if idx % 2 == 0 else "assistant"
            raw_role = str(t.get("role") or t.get("from") or "").strip().lower()
            role = "user" if raw_role in ("user", "human", "usuario") else (
                "assistant" if raw_role in ("assistant", "gpt", "consumer-llm", "asistente") else raw_role
            )
            content = str(t.get("content") or t.get("value") or "").strip()
            if role != expected or len(content) < 25:
                ok = False
                break
            cleaned.append({"role": role, "content": content})
        if ok:
            valid.append({
                "category": str(ex.get("category", "market_sizing_demand")).strip().lower(),
                "turns": cleaned,
            })
    return valid


async def call_deepinfra(
    client: httpx.AsyncClient,
    api_key: str,
    sys_msg: str,
    user_msg: str,
    max_tokens: int = 4400,
    temperature: float = 0.45,
    retries: int = 5,
) -> tuple[dict[str, Any], dict[str, Any]]:
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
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
            resp = await client.post(DEEPINFRA_URL, headers=headers, json=payload, timeout=110.0)
            if resp.status_code == 200:
                data = resp.json()
                parsed = parse_json_payload(data["choices"][0]["message"]["content"])
                return parsed, data.get("usage") or {}
            if resp.status_code in (429, 500, 502, 503, 504):
                await asyncio.sleep(min(25.0, (2 ** attempt) + random.uniform(0.3, 1.2)))
                continue
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
        except Exception as exc:
            last_err = exc
            await asyncio.sleep(min(25.0, (2 ** attempt) + random.uniform(0.3, 1.2)))
    raise RuntimeError(f"DeepInfra failed after {retries} attempts: {last_err}")


async def run_generation(args: argparse.Namespace) -> None:
    api_key = load_api_key()
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DATASET_DIR / "raw_consumer_qa.jsonl"

    done_ids: set[str] = set()
    existing_rows = 0
    if out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                done_ids.add(json.loads(ln)["source_id"])
                existing_rows += 1
            except Exception:
                pass

    units = [
        json.loads(ln)
        for ln in (CORPUS_DIR / "consumer_knowledge_units.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    todo = [u for u in units if u["unit_id"] not in done_ids]
    if args.limit > 0:
        todo = todo[: args.limit]

    total = len(todo)
    print(f"Loaded {len(done_ids)} done units ({existing_rows} rows). Queueing {total} units (concurrency={args.concurrency})...", flush=True)
    if total == 0:
        print("All units already generated!")
        return

    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    stats = {"completed": 0, "failed": 0, "examples_written": 0, "cost_usd": 0.0}
    t0 = time.time()

    limits = httpx.Limits(max_connections=args.concurrency + 6, max_keepalive_connections=args.concurrency)
    async with httpx.AsyncClient(limits=limits) as client:
        async def worker(unit: dict[str, Any]) -> None:
            async with sem:
                uid = unit["unit_id"]
                n_ex = examples_per_unit(unit)
                sys_msg, user_msg = build_prompt(unit, n_ex)
                try:
                    parsed, usage = await call_deepinfra(client, api_key, sys_msg, user_msg)
                    exs = validate_examples(parsed)
                    if not exs:
                        raise RuntimeError("Zero valid examples parsed")
                    lines = []
                    for idx, ex in enumerate(exs):
                        rec = {
                            "example_id": f"{uid}_ex{idx+1:02d}",
                            "source_id": uid,
                            "unit_type": unit["unit_type"],
                            "code": unit["code"],
                            "title": unit["title"],
                            "scian_code": unit["scian_code"],
                            "ccif_div": unit["ccif_div"],
                            "lang": unit["lang"],
                            "source_citation": unit["source_citation"],
                            "has_pulse_voice": unit.get("has_pulse_voice", False),
                            "category": ex["category"],
                            "turns": ex["turns"],
                            "source_snippet": unit["text"][:1800],
                        }
                        lines.append(json.dumps(rec, ensure_ascii=False))
                    async with lock:
                        with out_path.open("a", encoding="utf-8") as f:
                            for ln in lines:
                                f.write(ln + "\n")
                        stats["completed"] += 1
                        stats["examples_written"] += len(lines)
                        stats["cost_usd"] += float(usage.get("estimated_cost", 0.0) or 0.0)
                        if stats["completed"] % 15 == 0 or stats["completed"] == total:
                            el = time.time() - t0
                            eta = (total - stats["completed"]) / max(stats["completed"] / max(el, 0.1), 1e-6)
                            print(
                                f"[{stats['completed']}/{total}] +{stats['examples_written']} examples | "
                                f"failed={stats['failed']} | cost=${stats['cost_usd']:.3f} | "
                                f"elapsed={el:.0f}s | eta={eta:.0f}s",
                                flush=True,
                            )
                except Exception as exc:
                    async with lock:
                        stats["failed"] += 1
                        print(f"[FAIL] {uid}: {exc}", flush=True)

        await asyncio.gather(*(worker(u) for u in todo))

    print("\n=== CONSUMER-LLM GENERATION SUMMARY ===")
    print(json.dumps({**stats, "elapsed_sec": round(time.time() - t0, 1)}, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--concurrency", type=int, default=18)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    asyncio.run(run_generation(args))


if __name__ == "__main__":
    main()
