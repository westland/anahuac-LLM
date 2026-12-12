"""
Enrutador Citation-RAG Local de Alta Velocidad (<15 ms, SQLite FTS5 solo lectura)
para la Plataforma de los Seis Agentes de IA — Universidad Anáhuac Mayab.

Conecta dos bases especializadas desplegadas en /opt/anahuac-six-agents/rag_dbs/:
  1. `consumer_citation_rag.db` (3,543 registros citados: 9 bases INEGI 2024-2026 +
     pulse-mexico.com / MexicoConsumerPulse + GIM/GGI 3e Prefacio y Cap. 1-6)
     -> Usada por Camila (2.º) y Valeria (4.º) junto con `consumer-llm`.
  2. `gim_citation_rag.db` (632 páginas bilingües EN+ES de Global Innovation Management 3e
     y Gestión Global de la Innovación 3e, Cap. 0-14)
     -> Usada por Diego (2.º), Mateo (4.º), León (2.º) y Alex (4.º) junto con `gim-llm`.

© J. Christopher Westland, todos los derechos reservados
"""

from __future__ import annotations

import os
import re
import sqlite3
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent

CONSUMER_RAG_CANDIDATES = [
    os.getenv("CONSUMER_RAG_DB_PATH", ""),
    str(BASE_DIR / "rag_dbs" / "consumer_citation_rag.db"),
    "/opt/anahuac-six-agents/rag_dbs/consumer_citation_rag.db",
    r"c:\Users\chris\Desktop\innovation_LLMs\consumer_llm\rag\consumer_citation_rag.db",
]

GIM_RAG_CANDIDATES = [
    os.getenv("GIM_RAG_DB_PATH", ""),
    str(BASE_DIR / "rag_dbs" / "gim_citation_rag.db"),
    "/opt/anahuac-six-agents/rag_dbs/gim_citation_rag.db",
    r"c:\Users\chris\Desktop\innovation_LLMs\rag\gim_citation_rag.db",
]

STOPWORDS = {
    "hola", "buenos", "dias", "tardes", "noches", "quiero", "queremos", "tengo", "tenemos",
    "para", "como", "con", "por", "una", "uno", "unos", "unas", "los", "las", "del", "que",
    "cual", "donde", "cuando", "sobre", "este", "esta", "estos", "estas", "son", "fue", "ser",
    "tiene", "tienen", "puede", "pueden", "the", "and", "for", "that", "with", "this", "from",
    "are", "was", "were", "have", "has", "not", "but", "what", "which", "how", "why", "when",
    "equipo", "anahuac", "mayab", "camila", "valeria", "diego", "mateo", "leon", "alex",
    "proyecto", "idea", "ideas", "negocio", "empresa", "sesion", "semestre",
}

BILINGUAL_BRIDGE = {
    "agua": "water suministro tinaco cisterna",
    "water": "agua suministro tinaco",
    "electricidad": "electricity cfe apagones energia",
    "cfe": "electricidad apagones 0451",
    "internet": "ecommerce compras linea endutih",
    "ecommerce": "internet compras linea endutih",
    "comida": "alimentos restaurantes fondas",
    "restaurante": "restaurantes comida alimentos",
    "abarrotes": "tienditas comercio 4611",
    "salud": "farmacias medicamentos salud",
    "transporte": "movilidad transporte uber",
    "vivienda": "renta alquiler vivienda",
    "clima": "minisplit aire electrodomesticos",
    "plomeria": "mantenimiento reparacion 0432",
    "prototipo": "prototype feature map atributos",
    "atributos": "feature map diferenciadores",
    "competencia": "competitive arena entrance strategies",
    "canal": "channels consumption chain cadena consumo",
    "modelo": "business model morphological box caja morfologica",
    "plataforma": "platform service software cuatro estantes",
}


def _strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s or "") if not unicodedata.combining(c))


def _resolve_db(candidates: List[str]) -> Optional[Path]:
    for cand in candidates:
        if cand and Path(cand).exists():
            return Path(cand)
    return None


def _extract_terms(query: str) -> List[str]:
    norm = _strip_accents(query.lower())
    tokens = re.findall(r"[a-z0-9]+(?:[.\-][a-z0-9]+)?", norm)
    priority: List[str] = []
    regular: List[str] = []
    markers = {"enigh", "eng", "denue", "emec", "imcp", "endutih", "enco", "inpc", "ccif", "scian", "merida", "yucatan"}
    for tok in tokens:
        if len(tok) <= 2 or tok in STOPWORDS:
            continue
        if (tok.isdigit() and 2 <= len(tok) <= 6) or tok in markers:
            if tok not in priority:
                priority.append(tok)
        elif tok not in regular:
            regular.append(tok)
    out: List[str] = []
    for t in priority + regular:
        if t not in out:
            out.append(t)
    return out[:22]


def _fts_query_from_terms(terms: List[str]) -> str:
    fts_tokens: List[str] = []
    for t in terms:
        safe = t.replace('"', "")
        if safe:
            fts_tokens.append(f'"{safe}"')
            if safe in BILINGUAL_BRIDGE:
                for b in BILINGUAL_BRIDGE[safe].split():
                    fts_tokens.append(f'"{b}"')
    return " OR ".join(dict.fromkeys(fts_tokens))


def search_consumer_rag(query: str, top_k: int = 2) -> List[Dict[str, Any]]:
    """Query `consumer_citation_rag.db` (INEGI 9 sources + pulse-mexico + GIM Ch. 1-6) in <15 ms."""
    db_path = _resolve_db(CONSUMER_RAG_CANDIDATES)
    if not db_path:
        return []
    terms = _extract_terms(query)
    if not terms:
        return []
    fts_q = _fts_query_from_terms(terms)
    if not fts_q:
        return []

    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=3.0)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT d.doc_id, d.doc_type, d.source_tag, d.citation, d.state_name,
                   d.ccif_code, d.scian_code, d.title, d.text,
                   bm25(documents_fts, 0.0, 3.0, 4.0, 4.0, 2.5, 1.0) AS bm25_score
            FROM documents_fts
            JOIN documents d ON d.id = documents_fts.rowid
            WHERE documents_fts MATCH ?
            ORDER BY bm25_score ASC
            LIMIT 24
            """,
            (fts_q,),
        ).fetchall()
    except Exception:
        return []
    finally:
        conn.close()

    code_tokens = [t for t in terms if t.isdigit() and 2 <= len(t) <= 6]
    scored: List[Dict[str, Any]] = []
    for r in rows:
        blob = _strip_accents(f"{r['title']} {r['ccif_code']} {r['scian_code']} {r['state_name']} {r['text']}".lower())
        matched = sum(1 for t in terms if t in blob)
        cov = matched / max(len(terms), 1)
        code_bonus = 5.0 if any(ct in (r["ccif_code"], r["scian_code"]) for ct in code_tokens) else 0.0
        dossier_bonus = 1.8 if r["source_tag"] == "INEGI+PULSE_DOSSIER" else 0.0
        # Prefer Spanish GIM pages on Spanish portal when tying
        es_bonus = 0.8 if r["source_tag"] == "GIM_3E_ES" else 0.0
        sc = (-float(r["bm25_score"])) + (cov * 6.0) + code_bonus + dossier_bonus + es_bonus
        scored.append({
            "score": round(sc, 2),
            "doc_type": r["doc_type"],
            "citation": r["citation"],
            "title": r["title"],
            "snippet": re.sub(r"\s+", " ", str(r["text"] or "")).strip()[:280],
        })
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


def search_gim_rag(query: str, top_k: int = 2, prefer_lang: str = "es") -> List[Dict[str, Any]]:
    """Query `gim_citation_rag.db` (632 bilingual pages of GIM/GGI 3e, Ch. 0-14) in <15 ms."""
    db_path = _resolve_db(GIM_RAG_CANDIDATES)
    if not db_path:
        return []
    terms = _extract_terms(query)
    if not terms:
        return []
    fts_q = _fts_query_from_terms(terms)
    if not fts_q:
        return []

    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=3.0)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT p.page_id, p.lang, p.short_cite, p.chapter_num, p.chapter_title,
                   p.book_page, p.pdf_page, p.text,
                   bm25(pages_fts, 0.0, 2.5, 1.0) AS bm25_score
            FROM pages_fts
            JOIN pages p ON p.id = pages_fts.rowid
            WHERE pages_fts MATCH ?
            ORDER BY bm25_score ASC
            LIMIT 24
            """,
            (fts_q,),
        ).fetchall()
    except Exception:
        return []
    finally:
        conn.close()

    scored: List[Dict[str, Any]] = []
    for r in rows:
        blob = _strip_accents(f"{r['chapter_title']} {r['text']}".lower())
        matched = sum(1 for t in terms if t in blob)
        cov = matched / max(len(terms), 1)
        lang_bonus = 2.0 if r["lang"] == prefer_lang else 0.0
        sc = (-float(r["bm25_score"])) + (cov * 5.0) + lang_bonus
        cite = (
            f"[{r['short_cite']}, Cap. {r['chapter_num']}, Pág. {r['book_page']}]"
            if r["lang"] == "es"
            else f"[{r['short_cite']}, Ch. {r['chapter_num']}, p. {r['book_page']}]"
        )
        scored.append({
            "score": round(sc, 2),
            "doc_type": f"gim_ch{int(r['chapter_num']):02d}",
            "citation": cite,
            "title": f"{r['chapter_title']} (p. {r['book_page']})",
            "snippet": re.sub(r"\s+", " ", str(r["text"] or "")).strip()[:280],
        })
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


def format_compact_rag_note(hits: List[Dict[str, Any]], max_chars_each: int = 210) -> str:
    """Format top-K Citation-RAG hits into a tight, Maxwell-friendly context snippet."""
    if not hits:
        return ""
    lines = []
    for h in hits:
        snip = h["snippet"][:max_chars_each].rstrip()
        lines.append(f"{h['citation']}: {snip}")
    return " | ".join(lines)


def get_specialized_rag_status() -> Dict[str, Any]:
    """Return status & document counts for both specialized Citation-RAG SQLite DBs."""
    out: Dict[str, Any] = {
        "consumer_rag": {"connected": False, "docs": 0},
        "gim_rag": {"connected": False, "pages": 0},
    }
    cp = _resolve_db(CONSUMER_RAG_CANDIDATES)
    if cp:
        try:
            c = sqlite3.connect(f"file:{cp.as_posix()}?mode=ro", uri=True, timeout=2.0)
            cnt = int(c.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
            c.close()
            out["consumer_rag"] = {"connected": True, "path": str(cp), "docs": cnt}
        except Exception as e:
            out["consumer_rag"] = {"connected": False, "error": str(e)}

    gp = _resolve_db(GIM_RAG_CANDIDATES)
    if gp:
        try:
            c = sqlite3.connect(f"file:{gp.as_posix()}?mode=ro", uri=True, timeout=2.0)
            cnt = int(c.execute("SELECT COUNT(*) FROM pages").fetchone()[0])
            c.close()
            out["gim_rag"] = {"connected": True, "path": str(gp), "pages": cnt}
        except Exception as e:
            out["gim_rag"] = {"connected": False, "error": str(e)}

    return out
