#!/usr/bin/env python3
r"""
Step 4: Merge `pulse-mexico.com` & `MexicoConsumerPulse` Scraped Consumer Intelligence
into the Unified INEGI Industry (SCIAN) & Product Class (CCIF) Master Dataset.

Sources merged (losslessly deduplicated):
  - raw/pulse_mexico/live_anahuac_opportunity_register.db  (461 consumer_pain_points,
    595 opportunities, 17 mercadolibre_signals, 25 peer_city_benchmarks, 450 amu_cohort_projects)
  - C:\Users\chris\Desktop\BRAINSTORMING - INNOVATIONS\hetzner_mexico_consumer_insights.db (39 daily_reports + cross-check)
  - C:\Users\chris\Desktop\Market Research Mexico\data\mexico_consumer_insights.db (cross-check)

Classifies all 461 scraped consumer pain points and 17 Mercado Libre product signals
into exact official 4-digit CCIF Product Classes & 4-digit SCIAN Industry Codes
using DeepInfra Qwen/Qwen2.5-72B-Instruct (cached to raw/pulse_mexico/classified_taxonomy_cache.json),
then merges all tables into inegi_mexico_market_master.db and refreshes:
  - exports/master_unified_by_product_class.csv
  - exports/master_unified_by_industry_scian.csv
  - exports/master_unified_long_facts.csv.gz
  - exports/fact_pulse_*.csv
  - exports/unsloth_studio_inegi_industry_profiles.jsonl & .csv
"""

from __future__ import annotations

import asyncio
import csv
import gzip
import json
import os
import re
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
RAW_PULSE_DIR = ROOT / "raw" / "pulse_mexico"
EXPORT_DIR = ROOT / "exports"
DB_PATH = ROOT / "inegi_mexico_market_master.db"

LIVE_PULSE_DB = RAW_PULSE_DIR / "live_anahuac_opportunity_register.db"
HETZNER_MCP_DB = Path(r"C:\Users\chris\Desktop\BRAINSTORMING - INNOVATIONS\hetzner_mexico_consumer_insights.db")
LOCAL_MRM_DB = Path(r"C:\Users\chris\Desktop\Market Research Mexico\data\mexico_consumer_insights.db")
CACHE_PATH = RAW_PULSE_DIR / "classified_taxonomy_cache.json"

DEFAULT_DEEPINFRA_CFG = Path(r"c:\Users\chris\Desktop\COMEXUS PRESENT\.comexus_deepinfra.json")
DEEPINFRA_URL = "https://api.deepinfra.com/v1/openai/chat/completions"
CLASSIFIER_MODEL = "Qwen/Qwen2.5-72B-Instruct"

CITY_TO_STATE = [
    (r"cdmx|ciudad de m[eé]xico|mexico city|condesa|roma|polanco|coyoac[aá]n|del valle|narvarte|santa fe|iztapalapa", "09", "Ciudad de México"),
    (r"m[eé]rida|yucat[aá]n|progreso|valladolid|ticul|um[aá]n|kanas[ií]n|conkal", "31", "Yucatán"),
    (r"guadalajara|zapopan|jalisco|tlaquepaque|tonal[aá]|providencia|puerto vallarta", "14", "Jalisco"),
    (r"monterrey|san pedro|garza garc[ií]a|nuevo le[oó]n|apodaca|guadalupe.*nl", "19", "Nuevo León"),
    (r"sat[eé]lite|naucalpan|tlalnepantla|toluca|estado de m[eé]xico|edomex|metepec|interlomas", "15", "Estado de México"),
    (r"quer[eé]taro", "22", "Querétaro"),
    (r"canc[uú]n|playa del carmen|tulum|quintana roo|riviera maya", "23", "Quintana Roo"),
    (r"puebla|cholula", "21", "Puebla"),
    (r"tijuana|mexicali|ensenada|baja california(?! sur)", "02", "Baja California"),
    (r"cabo|la paz|baja california sur", "03", "Baja California Sur"),
    (r"le[oó]n|guanajuato|san miguel de allende|irapuato", "11", "Guanajuato"),
    (r"oaxaca", "20", "Oaxaca"),
    (r"veracruz|xalapa", "30", "Veracruz de Ignacio de la Llave"),
    (r"aguascalientes", "01", "Aguascalientes"),
    (r"san luis potos[ií]", "24", "San Luis Potosí"),
    (r"chihuahua|ju[aá]rez", "08", "Chihuahua"),
    (r"hermosillo|sonora", "26", "Sonora"),
    (r"culiac[aá]n|mazatl[aá]n|sinaloa", "25", "Sinaloa"),
    (r"morelia|michoac[aá]n", "16", "Michoacán de Ocampo"),
    (r"cuernavaca|morelos", "17", "Morelos"),
]


def infer_state(city: str, colonia: str = "", platform: str = "") -> tuple[str, str]:
    blob = f"{city} {colonia} {platform}".lower()
    for pat, code, name in CITY_TO_STATE:
        if re.search(pat, blob):
            return code, name
    return "00", "Nacional / No especificado"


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


def fallback_rule_classify(text: str, category: str) -> tuple[str, str]:
    """Deterministic fallback mapping to valid (ccif_4, scian_4)."""
    t = f"{text} {category}".lower()
    if any(k in t for k in ("agua", "tinaco", "cisterna", "bomba", "filtro", "sacmex", "japay", "fuga", "plomer", "hidraul")):
        return "0441", "2213"
    if any(k in t for k in ("luz", "cfe", "apag", "voltaje", "solar", "panel", "inversor", "bater", "eléctric", "electric")):
        return "0451", "2211"
    if any(k in t for k in ("gas ", "tanque", "calentador", "boiler")):
        return "0452", "4684"
    if any(k in t for k in ("aire acondicionado", "minisplit", "clima", "calor", "humedad", "electrodom", "refri", "lavadora", "aspiradora", "smart home")):
        return "0531", "4661"
    if any(k in t for k in ("renta", "depa", "departamento", "vivienda", "casero", "inmobiliaria", "airbnb", "colonia", "alquiler", "casa")):
        return "0462", "5311"
    if any(k in t for k in ("reparaci", "albañil", "carpinter", "pintor", "impermeab", "mantenimiento", "hogar", "ferreter")):
        return "0432", "2389"
    if any(k in t for k in ("internet", "telmex", "izzi", "totalplay", "fibra", "starlink", "wifi", "celular", "telcel")):
        return "0833", "5173"
    if any(k in t for k in ("sat", "trámite", "tramite", "gobierno", "profeco", "burocrac", "licencia", "pasaporte", "visa", "inm", "rfc", "factura")):
        return "1390", "5411"
    if any(k in t for k in ("estafa", "fraude", "mercado libre", "amazon", "envío", "paqueter", "reembolso", "importa", "aduana")):
        return "1811", "4691"
    if any(k in t for k in ("uber", "didi", "metro", "tráfico", "trafico", "bache", "auto", "coche", "transporte", "vuelo", "aeropuerto")):
        return "0732", "4853"
    if any(k in t for k in ("restaurante", "comida", "taco", "café", "cafe", "super", "abarrote", "despensa", "mercado")):
        return "1111", "7225"
    if any(k in t for k in ("médico", "medico", "doctor", "hospital", "farmacia", "salud", "dentista", "clínica", "seguro médico")):
        return "0621", "6211"
    if any(k in t for k in ("banco", "tarjeta", "crédito", "credito", "spei", "fintech", "seguro")):
        return "1221", "5221"
    if any(k in t for k in ("ropa", "calzado", "zapatos", "moda", "tenis")):
        return "0312", "4632"
    if any(k in t for k in ("hotel", "turismo", "viaje", "hospedaje", "cenote", "tour")):
        return "1120", "7211"
    if any(k in t for k in ("mascota", "perro", "gato", "veterinar")):
        return "0932", "5419"
    return "1734", "4691"


async def classify_batch_llm(
    client: httpx.AsyncClient,
    api_key: str,
    batch: list[dict[str, str]],
    ccif_menu: str,
    scian_menu: str,
) -> dict[str, tuple[str, str]]:
    sys_msg = (
        "You are an official INEGI economic statistician mapping Mexican consumer "
        "complaints and Mercado Libre products to exact official 4-digit CCIF/COICOP "
        "Product Classes and 4-digit SCIAN Industry Codes. Return STRICT JSON only."
    )
    user_msg = (
        "For each item below, pick the SINGLE best matching 4-digit CCIF product_class_code "
        "and the SINGLE best matching 4-digit SCIAN scian_4 from the valid menus below.\n\n"
        f"VALID CCIF 4-DIGIT PRODUCT CLASSES:\n{ccif_menu}\n\n"
        f"VALID SCIAN 4-DIGIT INDUSTRIES (examples—use any valid 4-digit SCIAN):\n{scian_menu}\n\n"
        "Return STRICT JSON:\n"
        "{\"mappings\": [{\"id\": \"...\", \"ccif_4\": \"0451\", \"scian_4\": \"2211\"}]}\n\n"
        f"ITEMS:\n{json.dumps(batch, ensure_ascii=False)}"
    )
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": CLASSIFIER_MODEL,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.0,
        "max_tokens": 1800,
        "response_format": {"type": "json_object"},
    }
    for attempt in range(2):
        try:
            r = await client.post(DEEPINFRA_URL, headers=headers, json=payload, timeout=40.0)
            if r.status_code == 200:
                txt = r.json()["choices"][0]["message"]["content"].strip()
                if txt.startswith("```"):
                    txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.I)
                data = json.loads(txt)
                out: dict[str, tuple[str, str]] = {}
                for m in data.get("mappings") or []:
                    if isinstance(m, dict) and m.get("id"):
                        out[str(m["id"])] = (
                            str(m.get("ccif_4", "")).strip()[:4],
                            str(m.get("scian_4", "")).strip()[:4],
                        )
                return out
        except Exception as exc:
            print(f"    [retry {attempt+1}] {exc}", flush=True)
            await asyncio.sleep(1.5)
    return {}


async def run_llm_classification(
    items: list[dict[str, str]],
    valid_ccif: set[str],
    valid_scian4: set[str],
    ccif_menu: str,
    scian_menu: str,
) -> dict[str, tuple[str, str]]:
    cache: dict[str, list[str]] = {}
    if CACHE_PATH.exists():
        cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))

    todo = [it for it in items if it["id"] not in cache]
    if todo:
        api_key = load_api_key()
        batch_size = 15
        batches = [todo[i : i + batch_size] for i in range(0, len(todo), batch_size)]
        sem = asyncio.Semaphore(12)
        done_b = 0
        print(f"  Classifying {len(todo)} pulse-mexico records into CCIF-4 + SCIAN-4 ({len(batches)} batches)...", flush=True)

        limits = httpx.Limits(max_connections=16, max_keepalive_connections=12)
        async with httpx.AsyncClient(limits=limits) as client:
            async def worker(b: list[dict[str, str]]) -> dict[str, tuple[str, str]]:
                nonlocal done_b
                async with sem:
                    res = await classify_batch_llm(client, api_key, b, ccif_menu, scian_menu)
                    done_b += 1
                    if done_b % 8 == 0 or done_b == len(batches):
                        print(f"    [classified {done_b}/{len(batches)} batches]", flush=True)
                    return res

            results = await asyncio.gather(*(worker(b) for b in batches))
            for res_map in results:
                for k, (c4, s4) in res_map.items():
                    cache[k] = [c4, s4]

        CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")

    # Validate against exact INEGI codes; fall back deterministically if any code is outside valid sets
    final_map: dict[str, tuple[str, str]] = {}
    for it in items:
        c4, s4 = cache.get(it["id"], ["", ""])
        fb_c4, fb_s4 = fallback_rule_classify(it["text"], it["category"])
        if c4 not in valid_ccif:
            c4 = fb_c4 if fb_c4 in valid_ccif else "1734"
        if s4 not in valid_scian4:
            s4 = fb_s4 if fb_s4 in valid_scian4 else "4691"
        final_map[it["id"]] = (c4, s4)
    return final_map


def load_pulse_sources() -> dict[str, list[dict[str, Any]]]:
    """Losslessly load and deduplicate all records from live pulse-mexico + Hetzner + local MRM DBs."""
    # 1. Consumer pain points (live_anahuac_opportunity_register.db is primary superset; cross-check older DBs)
    pains_by_hash: dict[str, dict[str, Any]] = {}

    conn_live = sqlite3.connect(f"file:{LIVE_PULSE_DB}?mode=ro", uri=True)
    conn_live.row_factory = sqlite3.Row
    for r in conn_live.execute("SELECT * FROM consumer_pain_points").fetchall():
        d = dict(r)
        k = (d.get("content_hash") or d.get("title") or str(d.get("id"))).strip()
        pains_by_hash[k] = {
            "pain_id": f"PAIN_{d['id']:04d}",
            "content_hash": k,
            "scope_mapped": d.get("scope_mapped") or "",
            "city": d.get("city") or "",
            "colonia": d.get("colonia") or "",
            "raw_category": d.get("category") or "",
            "audience": d.get("audience") or "",
            "urgency": d.get("urgency") or "Medium",
            "sentiment": d.get("sentiment") or "",
            "confidence": float(d.get("confidence") or 0.8) if "confidence" in d else 0.8,
            "title": d.get("title") or "",
            "content": (d.get("content") or "")[:1200],
            "source_platform": d.get("source_platform") or "",
            "source_url": d.get("source_url") or "",
            "matched_slang": d.get("matched_slang") or "",
            "problem_summary": d.get("problem_summary") or "",
            "solution_found": d.get("solution_found") or "",
            "venture_concept": d.get("venture_concept") or "",
            "solution_summary": d.get("solution_summary") or "",
            "timestamp": d.get("timestamp") or "",
        }

    # Backfill confidence score from hetzner_mexico_consumer_insights.db if available
    if HETZNER_MCP_DB.exists():
        ch = sqlite3.connect(f"file:{HETZNER_MCP_DB}?mode=ro", uri=True)
        ch.row_factory = sqlite3.Row
        for r in ch.execute("SELECT content_hash, confidence FROM consumer_problems").fetchall():
            k = (r["content_hash"] or "").strip()
            if k in pains_by_hash and r["confidence"] is not None:
                pains_by_hash[k]["confidence"] = float(r["confidence"])
        # Load all 39 daily reports
        daily_reports = [dict(r) for r in ch.execute("SELECT * FROM daily_reports ORDER BY report_date").fetchall()]
        ch.close()
    else:
        daily_reports = []

    # Cross-check local Market Research Mexico DB for any unique rows not in live
    if LOCAL_MRM_DB.exists():
        cl = sqlite3.connect(f"file:{LOCAL_MRM_DB}?mode=ro", uri=True)
        cl.row_factory = sqlite3.Row
        for r in cl.execute("SELECT * FROM consumer_problems").fetchall():
            d = dict(r)
            k = (d.get("content_hash") or d.get("title") or "").strip()
            if k and k not in pains_by_hash:
                pains_by_hash[k] = {
                    "pain_id": f"PAIN_LOC_{d['id']:04d}",
                    "content_hash": k,
                    "scope_mapped": "",
                    "city": d.get("city") or "",
                    "colonia": d.get("colonia") or "",
                    "raw_category": d.get("category") or "",
                    "audience": d.get("audience") or "",
                    "urgency": d.get("urgency") or "Medium",
                    "sentiment": d.get("sentiment") or "",
                    "confidence": float(d.get("confidence") or 0.8),
                    "title": d.get("title") or "",
                    "content": (d.get("content") or "")[:1200],
                    "source_platform": d.get("source_platform") or "",
                    "source_url": d.get("source_url") or "",
                    "matched_slang": d.get("matched_slang") or "",
                    "problem_summary": d.get("problem_summary") or "",
                    "solution_found": d.get("solution_found") or "",
                    "venture_concept": d.get("venture_concept") or "",
                    "solution_summary": d.get("solution_summary") or "",
                    "timestamp": d.get("timestamp") or d.get("created_at") or "",
                }
        cl.close()

    ml_signals = [dict(r) for r in conn_live.execute("SELECT * FROM mercadolibre_signals").fetchall()]
    opportunities = [dict(r) for r in conn_live.execute("SELECT * FROM opportunities").fetchall()]
    peer_benchmarks = [dict(r) for r in conn_live.execute("SELECT * FROM peer_city_benchmarks").fetchall()]
    cohort_projects = [dict(r) for r in conn_live.execute("SELECT * FROM amu_cohort_projects").fetchall()]
    conn_live.close()

    return {
        "pains": list(pains_by_hash.values()),
        "ml_signals": ml_signals,
        "opportunities": opportunities,
        "peer_benchmarks": peer_benchmarks,
        "cohort_projects": cohort_projects,
        "daily_reports": daily_reports,
    }


def write_dicts_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    cols = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    t0 = time.time()
    print("=== Step 4: Merging pulse-mexico.com & MexicoConsumerPulse into Unified INEGI Dataset ===", flush=True)
    pulse = load_pulse_sources()
    print(
        f"  Loaded: {len(pulse['pains'])} consumer pain points | {len(pulse['ml_signals'])} MercadoLibre signals | "
        f"{len(pulse['opportunities'])} opportunities | {len(pulse['peer_benchmarks'])} peer benchmarks | "
        f"{len(pulse['cohort_projects'])} AMU cohort projects | {len(pulse['daily_reports'])} daily reports",
        flush=True,
    )

    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row

    # Load valid INEGI CCIF-4 and SCIAN-4 menus from our master DB
    ccif_rows = conn.execute(
        "SELECT product_class_code, ccif_div, product_class_name, primary_scian_4 FROM dim_product_class_ccif ORDER BY product_class_code"
    ).fetchall()
    valid_ccif = {r["product_class_code"] for r in ccif_rows}
    ccif_to_scian4 = {r["product_class_code"]: r["primary_scian_4"] for r in ccif_rows}
    ccif_name_map = {r["product_class_code"]: r["product_class_name"] for r in ccif_rows}
    scian4_to_ccif: dict[str, str] = {}
    for r in ccif_rows:
        if r["primary_scian_4"] not in scian4_to_ccif:
            scian4_to_ccif[r["primary_scian_4"]] = r["product_class_code"]

    scian_rows = conn.execute(
        "SELECT scian_code, scian_name FROM dim_industry_scian WHERE scian_level = 4 ORDER BY scian_code"
    ).fetchall()
    valid_scian4 = {r["scian_code"] for r in scian_rows}
    scian_all_names = {
        r["scian_code"]: r["scian_name"]
        for r in conn.execute("SELECT scian_code, scian_name FROM dim_industry_scian").fetchall()
    }

    # Compact menus for classifier prompt (top 70 most relevant CCIF classes + key SCIAN-4 codes)
    top_ccif_rows = conn.execute(
        "SELECT product_class_code, product_class_name FROM master_unified_by_product_class ORDER BY enigh2024_annual_spend_m_mxn DESC LIMIT 75"
    ).fetchall()
    ccif_menu = "\n".join(f"{r['product_class_code']}: {r['product_class_name'][:60]}" for r in top_ccif_rows)
    key_scian_rows = conn.execute(
        "SELECT scian_code, scian_name FROM dim_industry_scian WHERE scian_level = 4 AND sector_2 IN ('22','23','43','46','48','49','51','52','53','54','56','61','62','71','72','81','93') LIMIT 110"
    ).fetchall()
    scian_menu = "\n".join(f"{r['scian_code']}: {r['scian_name'][:58]}" for r in key_scian_rows)

    # Build batch list for LLM taxonomy classification (461 pains + 17 ML signals = 478 items)
    cls_items: list[dict[str, str]] = []
    for p in pulse["pains"]:
        cls_items.append({
            "id": p["pain_id"],
            "category": p["raw_category"],
            "text": f"{p['title']} | {p['problem_summary']} | {p['venture_concept']}"[:320],
        })
    for ml in pulse["ml_signals"]:
        cls_items.append({
            "id": f"ML_{ml['id']:03d}",
            "category": ml.get("category") or "",
            "text": f"{ml.get('title','')} | {ml.get('failure_mode','')} | {ml.get('problem_summary','')}"[:320],
        })

    classified = asyncio.run(
        run_llm_classification(cls_items, valid_ccif, valid_scian4, ccif_menu, scian_menu)
    )

    # Enrich pains
    pain_enriched: list[dict[str, Any]] = []
    for p in pulse["pains"]:
        c4, s4 = classified[p["pain_id"]]
        st_code, st_name = infer_state(p["city"], p["colonia"], p["source_platform"])
        pain_enriched.append({
            **p,
            "state_code": st_code,
            "state_name": st_name,
            "ccif_div": c4[:2],
            "product_class_code": c4,
            "product_class_name": ccif_name_map.get(c4, c4),
            "scian_4": s4,
            "scian_name": scian_all_names.get(s4, ""),
        })

    # Enrich Mercado Libre signals
    ml_enriched: list[dict[str, Any]] = []
    for ml in pulse["ml_signals"]:
        mid = f"ML_{ml['id']:03d}"
        c4, s4 = classified[mid]
        st_code, st_name = infer_state(ml.get("city") or "", ml.get("colonia") or "", ml.get("seller_location") or "")
        ml_enriched.append({
            "ml_id": mid,
            "mlm_id": ml.get("mlm_id") or "",
            "product_type": ml.get("product_type") or "",
            "scope_mapped": ml.get("scope_mapped") or "",
            "title": ml.get("title") or "",
            "raw_category": ml.get("category") or "",
            "city": ml.get("city") or "",
            "state_code": st_code,
            "state_name": st_name,
            "price_mxn": float(ml.get("price_mxn") or 0.0),
            "rating": float(ml.get("rating") or 0.0),
            "review_count": int(ml.get("review_count") or 0),
            "trend_badge": ml.get("trend_badge") or "",
            "demand_growth": ml.get("demand_growth") or "",
            "failure_mode": ml.get("failure_mode") or "",
            "problem_summary": ml.get("problem_summary") or "",
            "venture_concept": ml.get("venture_concept") or "",
            "url": ml.get("url") or "",
            "ccif_div": c4[:2],
            "product_class_code": c4,
            "product_class_name": ccif_name_map.get(c4, c4),
            "scian_4": s4,
            "scian_name": scian_all_names.get(s4, ""),
        })

    # Enrich Opportunities (595 rows — already carry scian_code!)
    pain_by_title = {p["title"].strip().lower(): p for p in pain_enriched if p["title"]}
    opp_enriched: list[dict[str, Any]] = []
    for o in pulse["opportunities"]:
        raw_sc = re.sub(r"[^0-9]", "", str(o.get("scian_code") or ""))
        s4 = raw_sc[:4] if len(raw_sc) >= 4 else (raw_sc.ljust(4, "1") if raw_sc else "4691")
        if s4 not in valid_scian4:
            # try matching first 3 digits
            s3 = raw_sc[:3] if len(raw_sc) >= 3 else "469"
            matches = [v for v in valid_scian4 if v.startswith(s3)]
            s4 = matches[0] if matches else "4691"

        # Map opportunity to CCIF-4: via linked pain text, rule classifier, or SCIAN-4 reverse map
        txt_blob = f"{o.get('opportunity_concept','')} {o.get('sector_category','')} {o.get('col4_industry_sector','')}"
        c4 = scian4_to_ccif.get(s4)
        if not c4:
            c4, _ = fallback_rule_classify(txt_blob, str(o.get("sector_category") or ""))
            if c4 not in valid_ccif:
                c4 = "1734"

        st_code, st_name = infer_state(str(o.get("key_locations") or ""), str(o.get("scope") or ""))
        opp_enriched.append({
            "opp_code": o.get("opp_code") or f"OPP_{o['id']:04d}",
            "scope": o.get("scope") or "",
            "state_code": st_code,
            "state_name": st_name,
            "opportunity_concept": o.get("opportunity_concept") or "",
            "sector_category": o.get("sector_category") or "",
            "scian_code_raw": raw_sc,
            "scian_4": s4,
            "scian_name": scian_all_names.get(s4, ""),
            "ccif_div": c4[:2],
            "product_class_code": c4,
            "product_class_name": ccif_name_map.get(c4, c4),
            "target_persona": o.get("target_persona") or "",
            "nse_bracket": o.get("nse_bracket") or "",
            "investment_tier": o.get("investment_tier") or "",
            "capex_mid_mxn": float(o.get("capex_mid_mxn") or 0.0),
            "expected_cagr_pct": float(o.get("expected_cagr_pct") or 0.0),
            "gross_margin_pct": float(o.get("gross_margin_pct") or 0.0),
            "breakeven_months": float(o.get("breakeven_months") or 0.0),
            "demand_urgency_score": float(o.get("demand_urgency_score") or 0.0),
            "amu_5judge_composite": float(o.get("amu_5judge_Composite") or 0.0),
            "record_origin": o.get("record_origin") or "",
            "col1_customer_profile": (o.get("col1_customer_profile") or "")[:400],
            "col2_barriers_foda": (o.get("col2_barriers_foda") or "")[:400],
        })

    # Write all pulse-mexico fact tables into inegi_mexico_market_master.db
    with conn:
        conn.executescript(
            """
            DROP TABLE IF EXISTS fact_pulse_consumer_pain_points;
            DROP TABLE IF EXISTS fact_pulse_mercadolibre_signals;
            DROP TABLE IF EXISTS fact_pulse_opportunities;
            DROP TABLE IF EXISTS fact_pulse_peer_city_benchmarks;
            DROP TABLE IF EXISTS fact_pulse_amu_cohort_projects;
            DROP TABLE IF EXISTS fact_pulse_daily_reports;

            CREATE TABLE fact_pulse_consumer_pain_points (
                pain_id TEXT PRIMARY KEY,
                content_hash TEXT,
                scope_mapped TEXT,
                city TEXT,
                colonia TEXT,
                state_code TEXT,
                state_name TEXT,
                raw_category TEXT,
                ccif_div TEXT,
                product_class_code TEXT,
                product_class_name TEXT,
                scian_4 TEXT,
                scian_name TEXT,
                audience TEXT,
                urgency TEXT,
                sentiment TEXT,
                confidence REAL,
                title TEXT,
                content TEXT,
                source_platform TEXT,
                source_url TEXT,
                matched_slang TEXT,
                problem_summary TEXT,
                solution_found TEXT,
                venture_concept TEXT,
                solution_summary TEXT,
                timestamp TEXT
            );

            CREATE TABLE fact_pulse_mercadolibre_signals (
                ml_id TEXT PRIMARY KEY,
                mlm_id TEXT,
                product_type TEXT,
                scope_mapped TEXT,
                title TEXT,
                raw_category TEXT,
                city TEXT,
                state_code TEXT,
                state_name TEXT,
                price_mxn REAL,
                rating REAL,
                review_count INTEGER,
                trend_badge TEXT,
                demand_growth TEXT,
                failure_mode TEXT,
                problem_summary TEXT,
                venture_concept TEXT,
                url TEXT,
                ccif_div TEXT,
                product_class_code TEXT,
                product_class_name TEXT,
                scian_4 TEXT,
                scian_name TEXT
            );

            CREATE TABLE fact_pulse_opportunities (
                opp_code TEXT PRIMARY KEY,
                scope TEXT,
                state_code TEXT,
                state_name TEXT,
                opportunity_concept TEXT,
                sector_category TEXT,
                scian_code_raw TEXT,
                scian_4 TEXT,
                scian_name TEXT,
                ccif_div TEXT,
                product_class_code TEXT,
                product_class_name TEXT,
                target_persona TEXT,
                nse_bracket TEXT,
                investment_tier TEXT,
                capex_mid_mxn REAL,
                expected_cagr_pct REAL,
                gross_margin_pct REAL,
                breakeven_months REAL,
                demand_urgency_score REAL,
                amu_5judge_composite REAL,
                record_origin TEXT,
                col1_customer_profile TEXT,
                col2_barriers_foda TEXT
            );

            CREATE TABLE fact_pulse_peer_city_benchmarks (
                scian_code TEXT PRIMARY KEY,
                sector_name TEXT,
                sector_category TEXT,
                merida_31050_per_100k REAL,
                queretaro_per_100k REAL,
                san_pedro_mty_per_100k REAL,
                zapopan_gdl_per_100k REAL,
                peer_avg_per_100k REAL,
                arbitrage_multiplier REAL,
                datamexico_yucatan_imports_musd REAL,
                local_google_maps_rating REAL,
                priority_flag TEXT
            );

            CREATE TABLE fact_pulse_amu_cohort_projects (
                team_id TEXT PRIMARY KEY,
                team_name TEXT,
                semester TEXT,
                track_name TEXT,
                project_title TEXT,
                scope_mapped TEXT,
                core_description TEXT,
                target_user_or_segment TEXT,
                revenue_or_prototype_model TEXT
            );

            CREATE TABLE fact_pulse_daily_reports (
                report_date TEXT PRIMARY KEY,
                report_title TEXT,
                executive_summary TEXT,
                created_at TEXT
            );
            """
        )

        p_cols = list(pain_enriched[0].keys())
        conn.executemany(
            f"INSERT OR REPLACE INTO fact_pulse_consumer_pain_points ({','.join(p_cols)}) VALUES ({','.join(['?']*len(p_cols))})",
            [tuple(r[k] for k in p_cols) for r in pain_enriched],
        )

        m_cols = list(ml_enriched[0].keys())
        conn.executemany(
            f"INSERT OR REPLACE INTO fact_pulse_mercadolibre_signals ({','.join(m_cols)}) VALUES ({','.join(['?']*len(m_cols))})",
            [tuple(r[k] for k in m_cols) for r in ml_enriched],
        )

        o_cols = list(opp_enriched[0].keys())
        conn.executemany(
            f"INSERT OR REPLACE INTO fact_pulse_opportunities ({','.join(o_cols)}) VALUES ({','.join(['?']*len(o_cols))})",
            [tuple(r[k] for k in o_cols) for r in opp_enriched],
        )

        conn.executemany(
            "INSERT OR REPLACE INTO fact_pulse_peer_city_benchmarks VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                (
                    str(b.get("scian_code") or "").strip(),
                    b.get("sector_name") or "",
                    b.get("sector_category") or "",
                    float(b.get("merida_31050_per_100k") or 0.0),
                    float(b.get("queretaro_per_100k") or 0.0),
                    float(b.get("san_pedro_mty_per_100k") or 0.0),
                    float(b.get("zapopan_gdl_per_100k") or 0.0),
                    float(b.get("peer_avg_per_100k") or 0.0),
                    float(b.get("arbitrage_multiplier") or 0.0),
                    float(b.get("datamexico_yucatan_imports_musd") or 0.0),
                    float(b.get("local_google_maps_rating") or 0.0),
                    b.get("priority_flag") or "",
                )
                for b in pulse["peer_benchmarks"]
            ],
        )

        conn.executemany(
            "INSERT OR REPLACE INTO fact_pulse_amu_cohort_projects VALUES (?,?,?,?,?,?,?,?,?)",
            [
                (
                    str(c.get("team_id") or f"AMU_{c['id']}"),
                    c.get("team_name") or "",
                    c.get("semester") or "",
                    c.get("track_name") or "",
                    c.get("project_title") or "",
                    c.get("scope_mapped") or "",
                    (c.get("core_description") or "")[:500],
                    (c.get("target_user_or_segment") or "")[:250],
                    (c.get("revenue_or_prototype_model") or "")[:250],
                )
                for c in pulse["cohort_projects"]
            ],
        )

        conn.executemany(
            "INSERT OR REPLACE INTO fact_pulse_daily_reports VALUES (?,?,?,?)",
            [
                (
                    str(dr.get("report_date") or f"R_{dr['id']}"),
                    dr.get("report_title") or "",
                    (dr.get("executive_summary") or "")[:1200],
                    dr.get("created_at") or "",
                )
                for dr in pulse["daily_reports"]
            ],
        )

        conn.executescript(
            """
            CREATE INDEX idx_pulse_pain_cls ON fact_pulse_consumer_pain_points(product_class_code, scian_4, state_code);
            CREATE INDEX idx_pulse_ml_cls ON fact_pulse_mercadolibre_signals(product_class_code, scian_4);
            CREATE INDEX idx_pulse_opp_cls ON fact_pulse_opportunities(product_class_code, scian_4, state_code);
            """
        )

    # --- Aggregate pulse-mexico signals by Product Class (CCIF-4) & Industry (SCIAN) ---
    pains_by_ccif: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pains_by_scian: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in pain_enriched:
        pains_by_ccif[p["product_class_code"]].append(p)
        s4 = p["scian_4"]
        pains_by_scian[s4].append(p)
        if len(s4) >= 3:
            pains_by_scian[s4[:3]].append(p)
        if len(s4) >= 2:
            pains_by_scian[s4[:2]].append(p)

    ml_by_ccif: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ml_by_scian: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for m in ml_enriched:
        ml_by_ccif[m["product_class_code"]].append(m)
        s4 = m["scian_4"]
        ml_by_scian[s4].append(m)
        if len(s4) >= 3:
            ml_by_scian[s4[:3]].append(m)

    opp_by_ccif: dict[str, list[dict[str, Any]]] = defaultdict(list)
    opp_by_scian: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for o in opp_enriched:
        opp_by_ccif[o["product_class_code"]].append(o)
        s4 = o["scian_4"]
        opp_by_scian[s4].append(o)
        if len(s4) >= 3:
            opp_by_scian[s4[:3]].append(o)
        if len(s4) >= 2:
            opp_by_scian[s4[:2]].append(o)

    bench_by_scian: dict[str, float] = {}
    for b in pulse["peer_benchmarks"]:
        sc = re.sub(r"[^0-9]", "", str(b.get("scian_code") or ""))
        mult = float(b.get("arbitrage_multiplier") or 0.0)
        if sc:
            bench_by_scian[sc] = mult
            if len(sc) >= 4 and sc[:4] not in bench_by_scian:
                bench_by_scian[sc[:4]] = mult
            if len(sc) >= 3 and sc[:3] not in bench_by_scian:
                bench_by_scian[sc[:3]] = mult

    # --- Upgrade master_unified_by_product_class with pulse-mexico columns ---
    base_prod_rows = [dict(r) for r in conn.execute("SELECT * FROM master_unified_by_product_class").fetchall()]
    # Strip old pulse columns if re-running idempotently
    PULSE_P_COLS = [
        "pulse_pain_point_count", "pulse_high_urgency_pct", "pulse_avg_confidence",
        "pulse_top_platforms", "pulse_top_cities", "pulse_ml_signal_count",
        "pulse_ml_avg_price_mxn", "pulse_opportunity_count", "pulse_avg_5judge_score",
        "pulse_sample_pains",
    ]
    upgraded_prod: list[dict[str, Any]] = []
    for r in base_prod_rows:
        for pc in PULSE_P_COLS:
            r.pop(pc, None)
        c4 = r["product_class_code"]
        ps = pains_by_ccif.get(c4, [])
        ms = ml_by_ccif.get(c4, [])
        os_ = opp_by_ccif.get(c4, [])

        hi_urg = sum(
            1 for x in ps
            if str(x["urgency"]).strip().lower() in ("high", "critical", "alta", "4", "5")
            or (str(x["urgency"]).strip().replace(".", "", 1).isdigit() and float(x["urgency"]) >= 4.0)
        )
        avg_conf = round(sum(x["confidence"] for x in ps) / len(ps), 3) if ps else None
        top_plats = ", ".join(k for k, _ in Counter(x["source_platform"].split("(")[0].strip() for x in ps if x["source_platform"]).most_common(3))
        top_cities = ", ".join(k for k, _ in Counter(x["city"] for x in ps if x["city"]).most_common(3))
        ml_prices = [x["price_mxn"] for x in ms if x["price_mxn"] > 0]
        opp_scores = [x["amu_5judge_composite"] for x in os_ if x["amu_5judge_composite"] > 0]
        sample_pains = " | ".join(
            (x["problem_summary"] or x["title"])[:110] for x in ps[:3]
        )

        r.update({
            "pulse_pain_point_count": len(ps),
            "pulse_high_urgency_pct": round(100.0 * hi_urg / len(ps), 1) if ps else 0.0,
            "pulse_avg_confidence": avg_conf,
            "pulse_top_platforms": top_plats,
            "pulse_top_cities": top_cities,
            "pulse_ml_signal_count": len(ms),
            "pulse_ml_avg_price_mxn": round(sum(ml_prices) / len(ml_prices), 1) if ml_prices else None,
            "pulse_opportunity_count": len(os_),
            "pulse_avg_5judge_score": round(sum(opp_scores) / len(opp_scores), 2) if opp_scores else None,
            "pulse_sample_pains": sample_pains,
        })
        upgraded_prod.append(r)

    # --- Upgrade master_unified_by_industry_scian with pulse-mexico columns ---
    base_ind_rows = [dict(r) for r in conn.execute("SELECT * FROM master_unified_by_industry_scian").fetchall()]
    PULSE_I_COLS = [
        "pulse_pain_point_count", "pulse_ml_signal_count", "pulse_opportunity_count",
        "pulse_avg_5judge_score", "pulse_merida_arbitrage_mult", "pulse_sample_pains",
    ]
    upgraded_ind: list[dict[str, Any]] = []
    for r in base_ind_rows:
        for ic in PULSE_I_COLS:
            r.pop(ic, None)
        sc = r["scian_code"]
        s4 = r["rama_4"]
        # Exact match for 2/3/4-digit; inherit 4-digit parent signals for 6-digit classes
        ps = pains_by_scian.get(sc, pains_by_scian.get(s4, []) if r["scian_level"] >= 5 else [])
        ms = ml_by_scian.get(sc, ml_by_scian.get(s4, []) if r["scian_level"] >= 5 else [])
        os_ = opp_by_scian.get(sc, opp_by_scian.get(s4, []) if r["scian_level"] >= 5 else [])
        opp_scores = [x["amu_5judge_composite"] for x in os_ if x["amu_5judge_composite"] > 0]
        arb = bench_by_scian.get(sc) or bench_by_scian.get(s4) or bench_by_scian.get(r["subsector_3"])
        sample_pains = " | ".join((x["problem_summary"] or x["title"])[:100] for x in ps[:2])

        r.update({
            "pulse_pain_point_count": len(ps),
            "pulse_ml_signal_count": len(ms),
            "pulse_opportunity_count": len(os_),
            "pulse_avg_5judge_score": round(sum(opp_scores) / len(opp_scores), 2) if opp_scores else None,
            "pulse_merida_arbitrage_mult": arb,
            "pulse_sample_pains": sample_pains,
        })
        upgraded_ind.append(r)

    # Replace both master wide tables & rebuild FTS5 index inside SQLite
    with conn:
        conn.execute("DROP TABLE IF EXISTS master_unified_by_product_class;")
        pcols = list(upgraded_prod[0].keys())
        col_defs_p = ", ".join(
            f"{c} {'TEXT PRIMARY KEY' if c=='product_class_code' else ('INTEGER' if 'count' in c or 'households' in c or 'establishments' in c or 'employment' in c else ('REAL' if any(k in c for k in ('mxn','pct','ratio','index','score','confidence','shoppers')) else 'TEXT'))}"
            for c in pcols
        )
        conn.execute(f"CREATE TABLE master_unified_by_product_class ({col_defs_p});")
        conn.executemany(
            f"INSERT INTO master_unified_by_product_class ({','.join(pcols)}) VALUES ({','.join(['?']*len(pcols))})",
            [tuple(r[k] for k in pcols) for r in upgraded_prod],
        )

        conn.execute("DROP TABLE IF EXISTS master_unified_by_industry_scian;")
        icols = list(upgraded_ind[0].keys())
        col_defs_i = ", ".join(
            f"{c} {'TEXT PRIMARY KEY' if c=='scian_code' else ('INTEGER' if any(k in c for k in ('level','establishments','firms','present','ue','employment','count')) and 'est_employment' not in c else ('REAL' if any(k in c for k in ('mxn','pct','index','score','mult','est_employment')) else 'TEXT'))}"
            for c in icols
        )
        conn.execute(f"CREATE TABLE master_unified_by_industry_scian ({col_defs_i});")
        conn.executemany(
            f"INSERT INTO master_unified_by_industry_scian ({','.join(icols)}) VALUES ({','.join(['?']*len(icols))})",
            [tuple(r[k] for k in icols) for r in upgraded_ind],
        )

        # Rebuild FTS5 index including BOTH official INEGI classes AND live scraped pulse-mexico signals
        conn.execute("DROP TABLE IF EXISTS fts_taxonomy_search;")
        conn.execute(
            """
            CREATE VIRTUAL TABLE fts_taxonomy_search USING fts5(
                entity_type, code, name, details,
                tokenize='unicode61 remove_diacritics 2'
            );
            """
        )
        fts_rows = []
        for r in upgraded_prod:
            fts_rows.append((
                "PRODUCT_CLASS", r["product_class_code"], r["product_class_name"],
                f"{r['ccif_div_name_es']} | {r['sample_items']} | SCIAN {r['primary_scian_4']} | {r['pulse_sample_pains']}"
            ))
        for r in upgraded_ind:
            fts_rows.append((
                "INDUSTRY_SCIAN", r["scian_code"], r["scian_name"],
                f"Sector {r['sector_2']} Subsector {r['subsector_3']} | CCIF {r['mapped_ccif_divs']} | {r['pulse_sample_pains']}"
            ))
        for p in pain_enriched:
            fts_rows.append((
                "PULSE_CONSUMER_PAIN", p["pain_id"], p["title"],
                f"{p['city']} | {p['source_platform']} | CCIF {p['product_class_code']} | SCIAN {p['scian_4']} | {p['problem_summary']} | {p['venture_concept']}"
            ))
        for m in ml_enriched:
            fts_rows.append((
                "PULSE_MERCADOLIBRE", m["ml_id"], m["title"],
                f"{m['city']} | ${m['price_mxn']} MXN | CCIF {m['product_class_code']} | SCIAN {m['scian_4']} | {m['failure_mode']} | {m['problem_summary']}"
            ))
        conn.executemany("INSERT INTO fts_taxonomy_search VALUES (?,?,?,?)", fts_rows)

    conn.execute("ANALYZE;")
    conn.close()

    # --- Export Updated Master CSVs & Per-Table Pulse CSVs ---
    write_dicts_csv(EXPORT_DIR / "master_unified_by_product_class.csv", upgraded_prod)
    write_dicts_csv(EXPORT_DIR / "master_unified_by_industry_scian.csv", upgraded_ind)
    write_dicts_csv(EXPORT_DIR / "fact_pulse_consumer_pain_points.csv", pain_enriched)
    write_dicts_csv(EXPORT_DIR / "fact_pulse_mercadolibre_signals.csv", ml_enriched)
    write_dicts_csv(EXPORT_DIR / "fact_pulse_opportunities.csv", opp_enriched)
    write_dicts_csv(EXPORT_DIR / "fact_pulse_peer_city_benchmarks.csv", pulse["peer_benchmarks"])

    # --- Append pulse-mexico rows cleanly into master_unified_long_facts.csv.gz (idempotent rebuild from existing non-pulse lines) ---
    long_path = EXPORT_DIR / "master_unified_long_facts.csv.gz"
    tmp_long = EXPORT_DIR / "master_unified_long_facts.tmp.csv.gz"
    kept_lines = 0
    added_lines = 0
    with gzip.open(long_path, "rt", encoding="utf-8", newline="") as fin, gzip.open(tmp_long, "wt", encoding="utf-8", newline="") as fout:
        rdr = csv.reader(fin)
        w = csv.writer(fout)
        hdr = next(rdr)
        w.writerow(hdr)
        for row in rdr:
            if row and row[0].startswith("PULSE_MEXICO"):
                continue
            w.writerow(row)
            kept_lines += 1

        # Emit aggregated pulse-mexico consumer pain counts by state x CCIF-4 x SCIAN-4
        pain_grp = Counter((p["state_code"], p["state_name"], p["scian_4"], p["scian_name"], p["ccif_div"], p["product_class_code"], p["product_class_name"], p["source_platform"].split("(")[0].strip()) for p in pain_enriched)
        for (st, stn, s4, sn, div, c4, cn, plat), cnt in sorted(pain_grp.items()):
            w.writerow(["PULSE_MEXICO_CONSUMER_PAINS", "consumer_voice", "2026-Q4", "state" if st != "00" else "national", st, stn, s4, sn, div, c4, cn, plat, "scraped_consumer_pain_count", cnt, "posts"])
            added_lines += 1

        # Emit Mercado Libre product signals
        for m in ml_enriched:
            w.writerow(["PULSE_MEXICO_MERCADOLIBRE", "consumer_voice", "2026-Q4", "state" if m["state_code"] != "00" else "national", m["state_code"], m["state_name"], m["scian_4"], m["scian_name"], m["ccif_div"], m["product_class_code"], m["product_class_name"], m["title"][:60], "mercadolibre_price", m["price_mxn"], "MXN"])
            added_lines += 1

        # Emit pulse-mexico opportunities aggregated by scope/state x CCIF-4 x SCIAN-4
        opp_grp: dict[tuple, list[float]] = defaultdict(list)
        for o in opp_enriched:
            k = (o["state_code"], o["state_name"], o["scian_4"], o["scian_name"], o["ccif_div"], o["product_class_code"], o["product_class_name"], o["record_origin"])
            opp_grp[k].append(o["amu_5judge_composite"])
        for (st, stn, s4, sn, div, c4, cn, orig), scores in sorted(opp_grp.items()):
            w.writerow(["PULSE_MEXICO_OPPORTUNITIES", "opportunities", "2026-Q4", "state" if st != "00" else "national", st, stn, s4, sn, div, c4, cn, orig, "opportunity_count", len(scores), "count"])
            added_lines += 1

        # Emit peer-city benchmarks
        for b in pulse["peer_benchmarks"]:
            sc = str(b.get("scian_code") or "").strip()
            w.writerow(["PULSE_MEXICO_PEER_BENCHMARKS", "supply_arbitrage", "2026", "state", "31", "Yucatán", sc, b.get("sector_name", ""), "", "", "", "Merida_vs_Peers", "arbitrage_multiplier", float(b.get("arbitrage_multiplier") or 0.0), "ratio"])
            added_lines += 1

    tmp_long.replace(long_path)

    # --- Upgrade Unsloth Studio Industry & Product Profiles with live consumer pain voice ---
    profiles: list[dict[str, Any]] = []
    for r in sorted(upgraded_prod, key=lambda x: x["enigh2024_annual_spend_m_mxn"], reverse=True):
        if r["enigh2024_annual_spend_m_mxn"] <= 0 and r["pulse_pain_point_count"] == 0:
            continue
        pulse_note = ""
        if r["pulse_pain_point_count"] > 0 or r["pulse_opportunity_count"] > 0:
            pulse_note = (
                f" VOZ REAL DEL CONSUMIDOR (pulse-mexico.com / MexicoConsumerPulse): "
                f"{r['pulse_pain_point_count']} quejas/dolores reales capturados en {r['pulse_top_platforms'] or 'redes'} "
                f"({r['pulse_high_urgency_pct']}% urgencia alta; ciudades principales: {r['pulse_top_cities'] or 'Nacional'}), "
                f"{r['pulse_ml_signal_count']} señales Mercado Libre, {r['pulse_opportunity_count']} oportunidades evaluadas "
                f"(puntaje 5 jueces: {r['pulse_avg_5judge_score']}). Ejemplos de dolores: {r['pulse_sample_pains']}."
            )
        text = (
            f"Clase de Producto CCIF {r['product_class_code']} — {r['product_class_name']} "
            f"(División {r['ccif_div']}: {r['ccif_div_name_es']} / {r['ccif_div_name_en']}). "
            f"DEMANDA (ENIGH 2024): ${r['enigh2024_annual_spend_m_mxn']:,.1f}M MXN/año entre {r['enigh2024_buying_households']:,} hogares "
            f"(efectivo {r['enigh2024_cash_share_pct']}%, digital {r['enigh2024_card_digital_share_pct']}%, online {r['enigh2024_online_share_pct']}%). "
            f"ESTACIONALIDAD (ENG 2025): pico {r['eng2025_peak_quarter']} (ratio {r['eng2025_seasonality_peak_trough_ratio']}x). "
            f"INFLACIÓN (INPC): {r['inpc_latest_annual_inflation_pct']}%. E-COMMERCE (ENDUTIH 2025): {r['endutih2025_online_buyer_pct']}%. "
            f"OFERTA (SCIAN {r['primary_scian_4']}): {r['supply_denue2026_establishments']:,} empresas DENUE 2026, "
            f"${r['supply_ce2024_revenues_m_mxn']:,.1f}M MXN ingresos CE 2024.{pulse_note}"
        )
        profiles.append({
            "profile_id": f"CCIF_{r['product_class_code']}",
            "entity_type": "product_class",
            "code": r["product_class_code"],
            "name": r["product_class_name"],
            "primary_scian": r["primary_scian_4"],
            "annual_demand_m_mxn": r["enigh2024_annual_spend_m_mxn"],
            "pulse_pains": r["pulse_pain_point_count"],
            "text": text,
        })

    for r in sorted(upgraded_ind, key=lambda x: x["ce2024_revenues_m_mxn"], reverse=True):
        if r["scian_level"] not in (3, 4, 6) or (r["denue2026_establishments"] < 50 and r["ce2024_revenues_m_mxn"] < 500 and r["pulse_pain_point_count"] == 0):
            continue
        pulse_note = ""
        if r["pulse_pain_point_count"] > 0 or r["pulse_opportunity_count"] > 0:
            pulse_note = (
                f" SEÑALES CONSUMIDOR (pulse-mexico.com): {r['pulse_pain_point_count']} quejas Reddit/FB/ML, "
                f"{r['pulse_opportunity_count']} oportunidades (5-jueces={r['pulse_avg_5judge_score']}), "
                f"arbitraje Mérida={r['pulse_merida_arbitrage_mult']}x. Dolores: {r['pulse_sample_pains']}."
            )
        text = (
            f"Industria SCIAN {r['scian_code']} (Nivel {r['scian_level']}) — {r['scian_name']}. "
            f"DENUE 2026: {r['denue2026_establishments']:,} negocios en {r['denue2026_states_present']}/32 estados. "
            f"CE 2024: {r['ce2024_ue']:,} UE, {r['ce2024_employment']:,} trabajadores, ingresos ${r['ce2024_revenues_m_mxn']:,.1f}M MXN, "
            f"VA ${r['ce2024_value_added_m_mxn']:,.1f}M MXN. EMEC ({r['emec_latest_period'] or 'N/A'}): índice {r['emec_latest_rev_index']} (YoY {r['emec_rev_yoy_pct']}%). "
            f"DEMANDA CCIF ({r['mapped_ccif_divs'] or 'B2B'}): ${r['mapped_enigh2024_demand_m_mxn']:,.1f}M MXN.{pulse_note}"
        )
        profiles.append({
            "profile_id": f"SCIAN_{r['scian_code']}",
            "entity_type": "industry_scian",
            "code": r["scian_code"],
            "name": r["scian_name"],
            "primary_scian": r["scian_code"],
            "annual_demand_m_mxn": r["ce2024_revenues_m_mxn"],
            "pulse_pains": r["pulse_pain_point_count"],
            "text": text,
        })

    # Also add direct consumer-voice thematic profiles by Top City x Product Class
    with (EXPORT_DIR / "unsloth_studio_inegi_industry_profiles.jsonl").open("w", encoding="utf-8") as f:
        for p in profiles:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    write_dicts_csv(EXPORT_DIR / "unsloth_studio_inegi_profiles.csv", profiles)

    # Update summary JSON
    summary_path = ROOT / "unified_dataset_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    summary.update({
        "database_size_mb": round(DB_PATH.stat().st_size / (1024 * 1024), 2),
        "pulse_consumer_pain_points": len(pain_enriched),
        "pulse_mercadolibre_signals": len(ml_enriched),
        "pulse_opportunities": len(opp_enriched),
        "pulse_peer_city_benchmarks": len(pulse["peer_benchmarks"]),
        "pulse_amu_cohort_projects": len(pulse["cohort_projects"]),
        "pulse_daily_reports": len(pulse["daily_reports"]),
        "product_classes_with_pulse_voice": sum(1 for r in upgraded_prod if r["pulse_pain_point_count"] > 0 or r["pulse_opportunity_count"] > 0),
        "industries_with_pulse_voice": sum(1 for r in upgraded_ind if r["pulse_pain_point_count"] > 0 or r["pulse_opportunity_count"] > 0),
        "master_long_facts_rows": kept_lines + added_lines,
        "master_long_facts_gz_mb": round(long_path.stat().st_size / (1024 * 1024), 2),
        "unsloth_studio_profiles": len(profiles),
        "pulse_merge_sec": round(time.time() - t0, 1),
    })
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== PULSE-MEXICO + INEGI UNIFIED MERGE COMPLETE ===")
    print(json.dumps({
        "pulse_pains": len(pain_enriched),
        "pulse_ml_signals": len(ml_enriched),
        "pulse_opportunities": len(opp_enriched),
        "product_classes_enriched": summary["product_classes_with_pulse_voice"],
        "industries_enriched": summary["industries_with_pulse_voice"],
        "long_facts_total": kept_lines + added_lines,
        "db_size_mb": summary["database_size_mb"],
        "elapsed_sec": summary["pulse_merge_sec"],
    }, indent=2))


if __name__ == "__main__":
    main()
