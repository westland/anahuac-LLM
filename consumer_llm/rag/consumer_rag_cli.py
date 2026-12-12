#!/usr/bin/env python3
"""
consumer-llm Local Citation-RAG Engine & Interactive CLI.

Queries `consumer_llm/rag/consumer_citation_rag.db` (covering 100% of the 9
official INEGI datasets + live pulse-mexico.com / MexicoConsumerPulse consumer
voice) in <20 ms with accent-insensitive SQLite FTS5 + exact CCIF/SCIAN/state
reranking, and pairs seamlessly with ANY local Ollama model (`consumer-llm`,
`qwen2.5:7b`, `gemma4`, etc.) or OpenAI-compatible server.

Usage:
  # Pure local sub-20ms exact-citation lookup (no LLM required):
  python rag/consumer_rag_cli.py --search "suministro de agua tinacos CDMX ENIGH"
  python rag/consumer_rag_cli.py --search "ecommerce online buyers ENDUTIH 2025 Yucatan"

  # Grounded Q&A with local Ollama (works with fine-tuned consumer-llm OR stock qwen2.5:7b):
  python rag/consumer_rag_cli.py --ask "Compare water-supply consumer pains vs ENIGH 2024 demand and DENUE 2026 firms."
  python rag/consumer_rag_cli.py --ask "¿Qué oportunidad tiene Mérida en arbitraje de ciudades pares según DENUE y pulse-mexico?"

  # Interactive chat loop:
  python rag/consumer_rag_cli.py --chat
"""

from __future__ import annotations

import argparse
import os
import re
import sqlite3
import unicodedata
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = ROOT / "rag" / "consumer_citation_rag.db"

STOPWORDS = {
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
    "have", "has", "not", "but", "what", "which", "who", "how", "why", "when",
    "where", "about", "into", "their", "they", "does", "can", "should", "would",
    "your", "our", "mexico", "mexican", "inegi", "data", "explain", "compare",
    "los", "las", "del", "con", "por", "para", "una", "uno", "unos", "unas",
    "que", "como", "cual", "cuales", "quien", "donde", "cuando", "sobre", "entre",
    "este", "esta", "estos", "estas", "son", "fue", "ser", "tiene", "tienen",
    "puede", "pueden", "explica", "dime", "segun", "pero", "mas", "sus", "datos",
}

BILINGUAL_BRIDGE = {
    "water": "agua tinaco suministro",
    "agua": "water suministro tinaco",
    "electricity": "electricidad cfe apagones",
    "electricidad": "electricity cfe apagones",
    "ecommerce": "internet compras linea endutih",
    "online": "internet linea endutih",
    "food": "alimentos restaurantes comida",
    "restaurants": "restaurantes comida fondas",
    "housing": "vivienda renta alquiler",
    "rent": "renta alquiler vivienda",
    "groceries": "abarrotes despensa supermercados",
    "abarrotes": "groceries corner stores",
    "shoes": "calzado zapatos",
    "calzado": "shoes footwear",
    "clothing": "ropa vestir prendas",
    "health": "salud medicamentos farmacias",
    "pharmacy": "farmacias medicamentos",
    "transport": "transporte movilidad uber",
    "inflation": "inflacion precios inpc",
    "confidence": "confianza consumidor enco",
    "seasonality": "estacionalidad trimestre eng",
    "appliances": "electrodomesticos clima minisplit",
    "maintenance": "mantenimiento reparacion plomeria",
}


def strip_accents(s: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch)
    )


def detect_query_lang(query: str) -> str:
    q = query.lower()
    if re.search(r"[¿¡ñáéíóúü]", q):
        return "es"
    es_hits = len(
        re.findall(
            r"\b(que|como|cual|para|sobre|explica|estado|industria|mercado|consumidor|ventas|gasto|comercios|oportunidad)\b",
            q,
        )
    )
    en_hits = len(
        re.findall(
            r"\b(what|how|which|why|explain|compare|state|industry|market|consumer|sales|spending|businesses|opportunity)\b",
            q,
        )
    )
    return "es" if es_hits > en_hits else "en"


def extract_query_terms(query: str) -> list[str]:
    norm = strip_accents(query.lower())
    tokens = re.findall(r"[a-z0-9]+(?:[.\-][a-z0-9]+)?", norm)
    priority: list[str] = []
    regular: list[str] = []
    key_markers = {
        "enigh", "eng", "denue", "emec", "imcp", "endutih", "enco", "inpc",
        "ccif", "scian", "pulse", "pulse-mexico", "pulse-mexico.com", "merida", "yucatan",
    }
    for tok in tokens:
        if len(tok) <= 1 or tok in STOPWORDS:
            continue
        if (tok.isdigit() and 2 <= len(tok) <= 6) or tok in key_markers:
            if tok not in priority:
                priority.append(tok)
        elif tok not in regular:
            regular.append(tok)
    merged: list[str] = []
    for t in priority + regular:
        if t not in merged:
            merged.append(t)
    return merged[:32]


class ConsumerCitationRAG:
    def __init__(self, db_path: str | Path = DEFAULT_DB) -> None:
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(
                f"Consumer Citation-RAG DB not found at {self.db_path}. "
                "Run: python scripts/04_build_consumer_rag.py"
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    def search(
        self,
        query: str,
        top_k: int = 5,
        doc_type: str | None = None,
        state_code: str | None = None,
    ) -> list[dict[str, Any]]:
        terms = extract_query_terms(query)
        if not terms:
            return []

        fts_tokens: list[str] = []
        for t in terms:
            safe = t.replace('"', "")
            if safe:
                fts_tokens.append(f'"{safe}"')
                if safe in BILINGUAL_BRIDGE:
                    for b in BILINGUAL_BRIDGE[safe].split():
                        fts_tokens.append(f'"{b}"')
        fts_query = " OR ".join(dict.fromkeys(fts_tokens))

        where = ["documents_fts MATCH ?"]
        params: list[Any] = [fts_query]
        if doc_type:
            where.append("d.doc_type = ?")
            params.append(doc_type)
        if state_code:
            where.append("d.state_code = ?")
            params.append(state_code.zfill(2))

        sql = f"""
            SELECT
                d.doc_id, d.doc_type, d.source_tag, d.citation,
                d.state_code, d.state_name, d.ccif_code, d.scian_code,
                d.title, d.text,
                bm25(documents_fts, 0.0, 3.0, 4.0, 4.0, 2.5, 1.0) AS bm25_score
            FROM documents_fts
            JOIN documents d ON d.id = documents_fts.rowid
            WHERE {' AND '.join(where)}
            ORDER BY bm25_score ASC
            LIMIT ?
        """
        params.append(max(60, top_k * 12))

        conn = self._connect()
        try:
            rows = conn.execute(sql, params).fetchall()
        finally:
            conn.close()

        # Rerank: BM25 + term coverage + exact CCIF/SCIAN code match + dossier richness boost
        code_tokens = [t for t in terms if t.isdigit() and 2 <= len(t) <= 6]
        scored: list[dict[str, Any]] = []
        for r in rows:
            blob = strip_accents(f"{r['title']} {r['ccif_code']} {r['scian_code']} {r['state_name']} {r['text']}".lower())
            matched = sum(1 for t in terms if t in blob)
            coverage = matched / max(len(terms), 1)
            code_bonus = 6.0 if any(ct in (r["ccif_code"], r["scian_code"]) for ct in code_tokens) else 0.0
            # Slight boost to comprehensive multi-source dossiers when scores tie
            dossier_bonus = 1.5 if r["source_tag"] == "INEGI+PULSE_DOSSIER" else 0.0
            score = (-float(r["bm25_score"])) + (coverage * 6.5) + code_bonus + dossier_bonus
            scored.append({
                "score": round(score, 3),
                "coverage": round(coverage, 3),
                "doc_id": r["doc_id"],
                "doc_type": r["doc_type"],
                "source_tag": r["source_tag"],
                "citation": r["citation"],
                "state_code": r["state_code"],
                "state_name": r["state_name"],
                "ccif_code": r["ccif_code"],
                "scian_code": r["scian_code"],
                "title": r["title"],
                "text": r["text"],
            })

        scored.sort(key=lambda x: x["score"], reverse=True)

        # Balanced cross-domain selection when a query fuses GIM Ch 1-6 ideation + INEGI/pulse-mexico market data
        if doc_type is None and top_k >= 3:
            q_norm = strip_accents(query.lower())
            has_gim_intent = bool(re.search(
                r"\b(westland|gim|ggi|feature map|mapa de atributos|subtraction|sustraccion|"
                r"morphological|morfologica|walkman|mad catz|consumption chain|cadena de consumo|"
                r"four-shelf|entrance strateg|estrategias de entrada|five-stage|workflow|chapter [1-6]|capitulo [1-6]|ideation|ideacion)\b",
                q_norm,
            ))
            has_market_intent = bool(code_tokens) or bool(re.search(
                r"\b(enigh|eng|denue|emec|imcp|endutih|enco|inpc|ccif|scian|pulse|pulse-mexico|"
                r"mexico|merida|yucatan|cdmx|monterrey|guadalajara|abarrotes|agua|water|electricidad|cfe|tianguis|mercado libre)\b",
                q_norm,
            ))
            if has_gim_intent and has_market_intent:
                gim_hits = [h for h in scored if h["doc_type"] == "gim_ideation_ch1_6"]
                mkt_hits = [h for h in scored if h["doc_type"] != "gim_ideation_ch1_6"]
                if gim_hits and mkt_hits:
                    n_gim = min(len(gim_hits), max(1, top_k // 2))
                    n_mkt = min(len(mkt_hits), top_k - n_gim)
                    # Prefer at least 1 INEGI product/industry/state dossier alongside pulse-mexico signals
                    selected_mkt: list[dict[str, Any]] = []
                    dossiers = [h for h in mkt_hits if h["doc_type"] in ("product_class", "industry_scian", "regional_state", "thematic_macro")]
                    if dossiers:
                        selected_mkt.append(dossiers[0])
                    for h in mkt_hits:
                        if len(selected_mkt) >= n_mkt:
                            break
                        if h not in selected_mkt:
                            selected_mkt.append(h)
                    combined = selected_mkt + gim_hits[:n_gim]
                    # Fill any leftover slots by score
                    for h in scored:
                        if len(combined) >= top_k:
                            break
                        if h not in combined:
                            combined.append(h)
                    combined.sort(key=lambda x: x["score"], reverse=True)
                    return combined[:top_k]

        return scored[:top_k]

    def format_context_block(self, hits: list[dict[str, Any]], max_chars_per_hit: int = 1900) -> str:
        if not hits:
            return "(No matching records found in consumer_citation_rag.db.)"
        parts = []
        for i, h in enumerate(hits, 1):
            parts.append(f"--- SOURCE {i}: {h['citation']} ---\n{h['text'][:max_chars_per_hit].strip()}")
        return "\n\n".join(parts)


def ask_grounded_llm(
    rag: ConsumerCitationRAG,
    question: str,
    endpoint: str,
    model: str,
    api_key: str = "ollama",
    top_k: int = 4,
    doc_type: str | None = None,
    state_code: str | None = None,
) -> dict[str, Any]:
    hits = rag.search(question, top_k=top_k, doc_type=doc_type, state_code=state_code)
    ctx = rag.format_context_block(hits)
    q_lang = detect_query_lang(question)

    sys_prompt = (
        "You are consumer-llm, an expert Mexican consumer-market intelligence and "
        "venture-ideation coach grounded in official INEGI datasets (ENIGH 2024, ENG 2025, "
        "Censos Económicos 2024, DENUE 2026, EMEC, IMCP, ENDUTIH 2025, ENCO, INPC), live "
        "pulse-mexico.com / MexicoConsumerPulse consumer signals, and the ideation, "
        "feature-map, business-model, platform, channel, and entry-strategy frameworks from "
        "Chapters 1-6 of J. Christopher Westland's Global Innovation Management (3rd Edition) "
        "and Gestión Global de la Innovación (3.ª edición). Answer using ONLY the verified "
        "records provided below, citing their exact bracketed source tags. Never fabricate "
        "figures or page numbers not present in the records. Respond in "
        + ("Latin American Spanish." if q_lang == "es" else "English.")
    )
    user_prompt = (
        f"VERIFIED INEGI + PULSE-MEXICO + GIM 3e (CH. 1-6) RECORDS:\n{ctx}\n\n"
        f"QUESTION:\n{question}\n\n"
        "CRITICAL: Every MXN figure, percentage, firm count, consumer pain, or book page number you cite "
        "MUST appear verbatim in the records above. Do NOT invent or estimate statistics not shown. "
        "Give a crisp, quantitative, industry-and-product-class organized analysis with exact bracketed citations."
    )

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    resp = httpx.post(
        endpoint.rstrip("/") + "/chat/completions",
        headers=headers,
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
            "max_tokens": 1200,
        },
        timeout=120.0,
    )
    resp.raise_for_status()
    answer = resp.json()["choices"][0]["message"]["content"].strip()
    return {
        "question": question,
        "answer": answer,
        "citations": [h["citation"] for h in hits],
        "hits": hits,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="consumer-llm Citation-RAG CLI")
    p.add_argument("--db", default=str(DEFAULT_DB))
    p.add_argument("--search", type=str, help="Instant local INEGI + pulse-mexico lookup")
    p.add_argument("--ask", type=str, help="Ask local LLM with automatic INEGI + pulse-mexico RAG")
    p.add_argument("--chat", action="store_true", help="Interactive grounded chat")
    p.add_argument("--doc-type", default=None)
    p.add_argument("--state", default=None, help="2-digit INEGI state code (e.g. 31 for Yucatán, 09 for CDMX)")
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--endpoint", default=os.environ.get("CONSUMER_LLM_BASE_URL", "http://localhost:11434/v1"))
    p.add_argument("--model", default=os.environ.get("CONSUMER_LLM_MODEL", "consumer-llm"))
    p.add_argument("--api-key", default=os.environ.get("CONSUMER_LLM_API_KEY", "ollama"))
    args = p.parse_args()

    rag = ConsumerCitationRAG(args.db)

    if args.search:
        hits = rag.search(args.search, top_k=args.top_k, doc_type=args.doc_type, state_code=args.state)
        for i, h in enumerate(hits, 1):
            print(f"\n[{i}] score={h['score']} type={h['doc_type']} {h['citation']}")
            print(f"    {h['title']}")
            print(f"    {h['text'][:380].replace(chr(10), ' ')}...")
        return

    if args.ask:
        res = ask_grounded_llm(
            rag, args.ask, endpoint=args.endpoint, model=args.model,
            api_key=args.api_key, top_k=args.top_k, doc_type=args.doc_type, state_code=args.state,
        )
        print(res["answer"])
        print("\nSources:")
        for c in res["citations"]:
            print("  -", c)
        return

    if args.chat:
        print(f"consumer-llm Citation-RAG interactive chat ({args.model} @ {args.endpoint})")
        print("Type 'quit' to exit.\n")
        while True:
            try:
                q = input("You> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q or q.lower() in ("quit", "exit"):
                break
            res = ask_grounded_llm(
                rag, q, endpoint=args.endpoint, model=args.model,
                api_key=args.api_key, top_k=args.top_k, doc_type=args.doc_type, state_code=args.state,
            )
            print(f"\nconsumer-llm> {res['answer']}\n")
            print("Citations:")
            for c in res["citations"]:
                print("  •", c)
            print()
        return

    p.print_help()


if __name__ == "__main__":
    main()
