"""
Conector SQLite + INEGI / DataMéxico / MexConsumerPulse (Solo Lectura)
para Camila (Ideación 2.º) y Valeria (Ideación 4.º).

Consulta en tiempo real anahuac_opportunity_register.db (1,736+ registros construidos
con INEGI DENUE, SAIC, ENIGH+AMAI, DataMéxico, MercadoLibre y MexConsumerPulse),
siempre citando FUENTE Y AÑO exactos y sin inventar jamás cifras.

© J. Christopher Westland, todos los derechos reservados
"""

import os
import re
import sqlite3
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

CANDIDATE_DB_PATHS = [
    os.getenv("ANAHUAC_OPPORTUNITY_DB_PATH", ""),
    "/opt/pulse-mexico-innovations/anahuac_opportunity_register.db",
    r"c:\Users\chris\Desktop\BRAINSTORMING - INNOVATIONS\anahuac_opportunity_register.db",
    str(Path(__file__).resolve().parent / "anahuac_opportunity_register.db"),
]

BILINGUAL_SYNONYM_GROUPS: List[Set[str]] = [
    {"mascota", "mascotas", "perro", "perros", "gato", "gatos", "veterinaria", "pet", "pets", "81291"},
    {"solar", "panel", "paneles", "fotovoltaico", "bateria", "baterias", "apagon", "apagones", "cfe", "energia", "electricidad", "voltaje", "33591", "33531", "23821"},
    {"aire", "acondicionado", "clima", "minisplit", "hvac", "calor", "refrigeracion", "811312", "23821", "5617"},
    {"agua", "sarro", "caliza", "filtro", "filtros", "purificadora", "osmosis", "japay", "cisterna", "plomeria", "23822", "33451"},
    {"casa", "casas", "hogar", "residencial", "mantenimiento", "alberca", "piscina", "jardineria", "limpieza", "5617"},
    {"inmobiliaria", "bienes", "raices", "terreno", "terrenos", "lote", "fideicomiso", "notaria", "proptech", "renta", "airbnb", "53131"},
    {"inah", "centro", "historico", "arquitectura", "restauracion", "casona", "patrimonio", "remodelacion", "construccion", "54131", "32733"},
    {"sargazo", "bloque", "bloques", "termico", "materiales", "ecologico", "bioconstruccion", "reciclaje", "residuos", "32733"},
    {"software", "ia", "inteligencia", "artificial", "whatsapp", "bot", "chatbot", "saas", "app", "aplicacion", "plataforma", "automatizacion", "crm", "pyme", "pymes", "5112", "51121"},
    {"fintech", "pagos", "spei", "fraude", "credito", "prestamo", "finanzas", "banco", "52232", "52229"},
    {"logistica", "flete", "envio", "envios", "aduana", "puerto", "progreso", "nearshoring", "transporte", "movilidad", "48851", "54151"},
    {"frio", "cadena", "refrigerado", "congelado", "bodega", "almacen", "entrega", "reparto", "49312"},
    {"turismo", "turista", "turistas", "viaje", "hotel", "cenote", "tren", "maya", "experiencia", "gastronomia", "48711", "56159"},
    {"salud", "medico", "medica", "clinica", "hospital", "pediatria", "urgencias", "laboratorio", "dentista", "psicologia", "62149"},
    {"cirugia", "recuperacion", "enfermeria", "rehabilitacion", "bienestar", "wellness", "62311"},
    {"adulto", "adultos", "mayor", "mayores", "retirado", "jubilado", "cuidado", "geriatria", "62331"},
    {"expat", "expats", "extranjero", "extranjeros", "nomada", "digital", "foraneo", "estudiante", "estudiantes", "campus", "temozon", "cholul", "conkal", "56111", "5617"},
    {"comida", "alimento", "alimentos", "restaurante", "restaurantes", "salsa", "habanero", "gourmet", "yucateca", "cocina", "bebida", "cafe", "panaderia", "snack", "31194", "31199"},
    {"agricultura", "campo", "agro", "citricos", "limon", "dron", "drones", "plaga", "invernadero", "miel", "ganaderia", "11511"},
    {"cosmetico", "piel", "bloqueador", "protector", "dermatologia", "belleza", "cofepris", "32562"},
    {"educacion", "tutoria", "clases", "idiomas", "capacitacion", "escuela", "universidad", "61169"},
    {"moda", "ropa", "textil", "artesania", "bordado", "calzado", "31522"},
]

STOPWORDS: Set[str] = {
    "hola", "buenos", "dias", "tardes", "noches", "quiero", "queremos", "pienso", "pensando",
    "tengo", "tenemos", "idea", "ideas", "hacer", "crear", "abrir", "vender", "negocio",
    "empresa", "proyecto", "producto", "productos", "servicio", "servicios", "cliente",
    "clientes", "mercado", "para", "como", "con", "por", "una", "uno", "unos", "unas",
    "los", "las", "del", "al", "que", "cual", "donde", "cuando", "quien", "sobre", "este",
    "esta", "estos", "estas", "eso", "estoy", "estamos", "somos", "equipo", "anahuac",
    "mayab", "merida", "yucatan", "mexico", "listo", "lista", "empezar", "comenzar",
    "gracias", "camila", "valeria", "diego", "mateo", "leon", "alex", "semestre", "tarea",
    "sesion", "categoria", "emprendimiento", "innovacion", "social", "porque", "tambien",
    "norte", "sur", "este", "oeste", "ciudad", "domicilio", "local", "zona", "centro",
}


def resolve_db_path() -> Optional[Path]:
    for cand in CANDIDATE_DB_PATHS:
        if cand and Path(cand).exists():
            return Path(cand)
    return None


def _connect_readonly(db_path: Path) -> sqlite3.Connection:
    uri = f"file:{db_path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=4.0)
    conn.row_factory = sqlite3.Row
    return conn


def _strip_accents(text: str) -> str:
    if not text:
        return ""
    norm = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in norm if not unicodedata.combining(ch)).lower()


def _tokenize(text: str) -> Tuple[List[str], Set[str]]:
    clean = _strip_accents(text)
    raw = re.findall(r"[a-z0-9]{3,}", clean)
    core = [w for w in raw if w not in STOPWORDS]
    expanded: Set[str] = set(core)
    for tok in core:
        stem = tok[:-1] if (len(tok) > 4 and tok.endswith("s")) else tok
        expanded.add(stem)
        for grp in BILINGUAL_SYNONYM_GROUPS:
            if tok in grp or stem in grp:
                expanded.update(grp)
    return core, expanded


def get_inegi_db_status() -> Dict[str, Any]:
    db_path = resolve_db_path()
    if not db_path:
        return {"connected": False, "path": None, "total_records": 0, "tables": {}}
    try:
        with _connect_readonly(db_path) as conn:
            cur = conn.cursor()
            counts = {}
            for tbl in (
                "opportunities",
                "consumer_pain_points",
                "peer_city_benchmarks",
                "mercadolibre_signals",
                "amu_cohort_projects",
                "data_sources_catalog",
            ):
                try:
                    counts[tbl] = int(cur.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
                except Exception:
                    counts[tbl] = 0
            return {
                "connected": True,
                "path": str(db_path),
                "total_records": sum(counts.values()),
                "tables": counts,
            }
    except Exception as exc:
        return {"connected": False, "path": str(db_path), "error": str(exc), "total_records": 0, "tables": {}}


def query_inegi_sqlite_for_ideation(student_text: str, semester: int = 2) -> Dict[str, Any]:
    """
    Recupera evidencia real de INEGI (DENUE, SAIC, ENIGH+AMAI), DataMéxico,
    comparativos entre ciudades SCIAN, quejas reales (MexConsumerPulse) y señales
    de MercadoLibre, formateada SIEMPRE con fuente y año verificables.
    """
    db_path = resolve_db_path()
    core_tokens, expanded_tokens = _tokenize(student_text or "")
    if not db_path or not core_tokens:
        return {
            "has_match": False,
            "db_connected": bool(db_path),
            "tokens": core_tokens,
            "opportunities": [],
            "benchmarks": [],
            "pain_points": [],
            "mercadolibre": [],
            "prompt_context": (
                "### CONTEXTO INEGI / SQLITE (anahuac_opportunity_register.db):\n"
                "El equipo aún no ha descrito un sector o producto específico, o no hay registros directos para estas palabras clave.\n"
                "REGLA ESTRICTA: Si preguntan una cifra de mercado que no aparece aquí, di exactamente: "
                "«No tengo un dato confiable sobre esto; ¿cómo podrían conseguirlo?» y sugiere fuentes reales (INEGI DENUE 2024, "
                "INEGI Censos Económicos / SAIC 2024, ENIGH 2022–2024, DataMéxico Secretaría de Economía 2024)."
            ),
        }

    opps_scored: List[Tuple[float, Dict[str, Any]]] = []
    bench_scored: List[Tuple[float, Dict[str, Any]]] = []
    pains_scored: List[Tuple[float, Dict[str, Any]]] = []
    ml_scored: List[Tuple[float, Dict[str, Any]]] = []

    try:
        with _connect_readonly(db_path) as conn:
            cur = conn.cursor()
            all_opps = [dict(r) for r in cur.execute("SELECT * FROM opportunities").fetchall()]
            all_bench = [dict(r) for r in cur.execute("SELECT * FROM peer_city_benchmarks").fetchall()]
            all_pains = [
                dict(r)
                for r in cur.execute(
                    "SELECT city, colonia, category, audience, urgency, title, problem_summary, venture_concept, source_platform "
                    "FROM consumer_pain_points ORDER BY urgency DESC LIMIT 300"
                ).fetchall()
            ]
            all_ml = [dict(r) for r in cur.execute("SELECT * FROM mercadolibre_signals").fetchall()]
    except Exception:
        return {
            "has_match": False,
            "db_connected": False,
            "tokens": core_tokens,
            "opportunities": [],
            "benchmarks": [],
            "pain_points": [],
            "mercadolibre": [],
            "prompt_context": "Base SQLite temporalmente no disponible. No inventes cifras; indica fuentes oficiales INEGI/DataMéxico.",
        }

    for row in all_opps:
        blob_title = _strip_accents(f"{row.get('opportunity_concept','')} {row.get('scian_code','')} {row.get('sector_category','')}")
        blob_rest = _strip_accents(
            f"{row.get('col1_customer_profile','')} {row.get('col2_barriers_foda','')} "
            f"{row.get('col4_industry_sector','')} {row.get('key_locations','')}"
        )
        score = 0.0
        for t in core_tokens:
            if re.search(rf"\b{re.escape(t)}", blob_title):
                score += 7.0
            if re.search(rf"\b{re.escape(t)}", blob_rest):
                score += 3.5
        for t in expanded_tokens - set(core_tokens):
            if t == str(row.get("scian_code") or ""):
                score += 10.0
            elif re.search(rf"\b{re.escape(t)}", blob_title):
                score += 4.5
            elif re.search(rf"\b{re.escape(t)}", blob_rest):
                score += 1.5
        if score >= 5.0:
            opps_scored.append((score, row))

    opps_scored.sort(key=lambda x: x[0], reverse=True)
    top_opps = [r for _, r in opps_scored[:3]]
    matched_scians = {str(r.get("scian_code") or "")[:4] for r in top_opps if r.get("scian_code")}

    for b in all_bench:
        b_blob = _strip_accents(f"{b.get('scian_code','')} {b.get('sector_name','')} {b.get('notes','')}")
        sc = 0.0
        if str(b.get("scian_code") or "")[:4] in matched_scians:
            sc += 12.0
        for t in expanded_tokens:
            if re.search(rf"\b{re.escape(t)}", b_blob):
                sc += 4.0
        if sc >= 4.0:
            bench_scored.append((sc, b))
    bench_scored.sort(key=lambda x: x[0], reverse=True)
    top_bench = [r for _, r in bench_scored[:2]]

    for p in all_pains:
        p_blob = _strip_accents(f"{p.get('category','')} {p.get('title','')} {p.get('problem_summary','')} {p.get('venture_concept','')}")
        sc = 0.0
        for t in core_tokens:
            if re.search(rf"\b{re.escape(t)}", p_blob):
                sc += 5.0
        for t in expanded_tokens - set(core_tokens):
            if re.search(rf"\b{re.escape(t)}", p_blob):
                sc += 2.5
        if sc >= 4.0:
            pains_scored.append((sc + float(p.get("urgency") or 0) * 0.2, p))
    pains_scored.sort(key=lambda x: x[0], reverse=True)
    top_pains = [r for _, r in pains_scored[:3]]

    for m in all_ml:
        m_blob = _strip_accents(f"{m.get('product_type','')} {m.get('title','')} {m.get('failure_mode','')} {m.get('venture_concept','')}")
        sc = 0.0
        for t in expanded_tokens:
            if re.search(rf"\b{re.escape(t)}", m_blob):
                sc += 4.0
        if sc >= 4.0:
            ml_scored.append((sc, m))
    ml_scored.sort(key=lambda x: x[0], reverse=True)
    top_ml = [r for _, r in ml_scored[:2]]

    has_match = bool(top_opps or top_bench or top_pains or top_ml)
    lines = [
        "### DATOS REALES EN VIVO DE SQLITE + INEGI (anahuac_opportunity_register.db):",
        "Usa SOLO estos datos verificados cuando ayuden a contrastar las ideas del equipo. CITA SIEMPRE FUENTE Y AÑO.",
        "Distingue claramente entre DATO (con fuente y año), SUPUESTO (por validar) y SUGERENCIA.",
    ]

    if top_bench:
        lines.append("\n[1. BENCHMARKS SECTORIALES SCIAN — Fuente: INEGI DENUE 2024 & SAIC Censos Económicos 2024]:")
        for b in top_bench:
            lines.append(
                f"- SCIAN {b.get('scian_code')} ({b.get('sector_name')}): "
                f"Mérida registra {b.get('merida_units_per_100k')} unidades económicas/100k hab. vs. "
                f"Querétaro {b.get('queretaro_units_per_100k')}, Monterrey {b.get('monterrey_units_per_100k')} y "
                f"Guadalajara {b.get('guadalajara_units_per_100k')} (brecha/arbitraje {b.get('arbitrage_multiplier')}x). "
                f"Fuente: INEGI DENUE / SAIC (2024)."
            )

    if top_opps:
        lines.append("\n[2. OPORTUNIDADES Y PERFIL GEOECONÓMICO — Fuente: INEGI DENUE/ENIGH 2022–2024 + DataMéxico SE 2024]:")
        for o in top_opps:
            cagr = o.get("expected_cagr_pct")
            capex = o.get("capex_mid_mxn")
            foda = str(o.get("col2_barriers_foda") or "")[:220]
            cust = str(o.get("col1_customer_profile") or "")[:200]
            line = (
                f"- [{o.get('opp_code')} | Ámbito: {o.get('scope')} | SCIAN {o.get('scian_code')}] "
                f"{o.get('opportunity_concept')}: Cliente/perfil: {cust} | Barreras/FODA: {foda}"
            )
            if semester == 4:
                line += f" | Crecimiento est. sector: {cagr}% anual | Inversión ref.: MXN {capex:,.0f}" if isinstance(capex, (int, float)) else ""
            line += " (Fuente: Base Anáhuac / INEGI DENUE-ENIGH & DataMéxico, 2024–2026)."
            lines.append(line)

    if top_pains:
        lines.append("\n[3. QUEJAS REALES DE CONSUMIDORES — Fuente: MexConsumerPulse / Foros México (2025–2026)]:")
        for p in top_pains:
            lines.append(
                f"- {p.get('city')} ({p.get('category')}, urgencia {p.get('urgency')}/10): "
                f"«{str(p.get('title') or '')[:110]}» — {str(p.get('problem_summary') or '')[:180]} "
                f"(Fuente: MexConsumerPulse / {p.get('source_platform') or 'Foro público'}, 2025–2026)."
            )

    if top_ml:
        lines.append("\n[4. SEÑALES DE FALLA EN COMPETIDORES — Fuente: MercadoLibre México (2026)]:")
        for m in top_ml:
            lines.append(
                f"- {m.get('product_type')} ({m.get('title')}, rating {m.get('rating')}/5 en {m.get('review_count')} reseñas): "
                f"Falla frecuente: {str(m.get('failure_mode') or '')[:160]} (Fuente: MercadoLibre México, 2026)."
            )

    if not has_match:
        lines.append(
            "- No se encontraron registros directos en SQLite para esas palabras clave exactas. "
            "Di con honestidad: «No tengo un dato confiable sobre esto en la base; ¿cómo podrían conseguirlo?» "
            "y recomienda consultar INEGI DENUE (2024), DataMéxico (2024) o entrevistas directas con usuarios."
        )

    if semester == 4:
        lines.append(
            "\nRECORDATORIO VALERIA (4.º): Puedes citar estos datos con fuente/año y explicar cómo estimar TAM/SAM/SOM, "
            "pero NUNCA calcules el TAM/SAM/SOM ni proyecciones financieras por el equipo."
        )
    else:
        lines.append(
            "\nRECORDATORIO CAMILA (2.º): Usa 1 dato breve con fuente y año a la vez para contrastar la matriz D/F/V; "
            "NO entres a precios, costos ni modelo financiero."
        )

    return {
        "has_match": has_match,
        "db_connected": True,
        "tokens": core_tokens,
        "opportunities": top_opps,
        "benchmarks": top_bench,
        "pain_points": top_pains,
        "mercadolibre": top_ml,
        "prompt_context": "\n".join(lines),
    }
