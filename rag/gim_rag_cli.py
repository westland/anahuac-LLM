#!/usr/bin/env python3
"""
gim-llm Local Citation-RAG Engine & Interactive CLI.

Queries the local SQLite FTS5 index (rag/gim_citation_rag.db) covering all 632
pages of Global Innovation Management (3rd Edition, EN) and Gestión Global de
la Innovación (3.ª edición, ES), returning exact chapter + book/PDF page
citations, and optionally forwarding the grounded context to Ollama (`gim-llm`)
or any OpenAI-compatible endpoint.

Usage examples:
  # Pure local sub-20ms exact-citation search (no LLM needed):
  python rag/gim_rag_cli.py --search "Mad Catz 2017 bankruptcy inverse cost value"
  python rag/gim_rag_cli.py --search "tokenómica margen bruto IA" --lang es

  # Grounded Q&A with local Ollama gim-llm:
  python rag/gim_rag_cli.py --ask "What exact margins characterize AI tokenomics vs SaaS?"
  python rag/gim_rag_cli.py --ask "Explica el modelo circular de Dorsey del Capítulo 14" --lang es

  # Interactive chat loop:
  python rag/gim_rag_cli.py --chat
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import unicodedata
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = ROOT / "rag" / "gim_citation_rag.db"

EN_STOPWORDS = {
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "what", "which", "who", "how", "why",
    "when", "where", "about", "into", "their", "there", "they", "them", "its",
    "does", "did", "can", "could", "should", "would", "will", "your", "our",
    "book", "chapter", "westland", "page", "explain", "tell", "give", "exact",
}

ES_STOPWORDS = {
    "los", "las", "del", "con", "por", "para", "una", "uno", "unos", "unas",
    "que", "como", "cual", "cuales", "quien", "donde", "cuando", "sobre",
    "entre", "este", "esta", "estos", "estas", "ese", "esa", "son", "fue",
    "ser", "tiene", "tienen", "puede", "pueden", "libro", "capitulo", "pagina",
    "explica", "explicame", "dime", "cual", "segun", "pero", "mas", "sus",
}

ALL_STOPWORDS = EN_STOPWORDS | ES_STOPWORDS

# Bilingual domain bridge so queries hit both editions when lang="auto"
BILINGUAL_BRIDGE = {
    "tokenomics": "tokenomica",
    "tokenomica": "tokenomics",
    "agentic": "agentica",
    "agentica": "agentic",
    "workflow": "flujo trabajo",
    "morphological": "morfologica",
    "morfologica": "morphological",
    "commoditization": "comoditizacion",
    "comoditizacion": "commoditization",
    "bootstrapping": "autofinanciamiento",
    "autofinanciamiento": "bootstrapping",
    "bullwhip": "latigo",
    "disruptive": "disruptiva",
    "disruptiva": "disruptive",
    "consumption": "consumo",
    "valuation": "valuacion",
    "valuacion": "valuation",
    "intellectual": "intelectual",
    "platform": "plataforma",
    "plataforma": "platform",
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
            r"\b(que|como|cual|para|sobre|explica|capitulo|innovacion|empresa|modelo|negocio|estrategia|clientes|canales|financiamiento)\b",
            q,
        )
    )
    en_hits = len(
        re.findall(
            r"\b(what|how|which|why|explain|chapter|innovation|business|strategy|customer|channel|financing|agentic|feature)\b",
            q,
        )
    )
    if es_hits > en_hits:
        return "es"
    return "en"


def extract_query_terms(query: str) -> list[str]:
    norm = strip_accents(query.lower())
    # Preserve tokens like 3x3, 2017, 55%, box 2.3, ch 14
    tokens = re.findall(r"[a-z0-9]+(?:[.\-][a-z0-9]+)?", norm)
    terms: list[str] = []
    for tok in tokens:
        if len(tok) <= 1:
            continue
        if tok in ALL_STOPWORDS:
            continue
        if tok not in terms:
            terms.append(tok)
    return terms[:14]


class GIMCitationRAG:
    def __init__(self, db_path: str | Path = DEFAULT_DB) -> None:
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(
                f"Citation-RAG database not found at {self.db_path}. "
                "Run: python scripts/04_build_citation_rag.py"
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    def search_pages(
        self,
        query: str,
        top_k: int = 5,
        lang: str = "auto",
        chapter: int | None = None,
    ) -> list[dict[str, Any]]:
        """Hybrid FTS5 BM25 + exact-phrase/number/box reranked page search."""
        target_lang = detect_query_lang(query) if lang == "auto" else lang
        terms = extract_query_terms(query)
        if not terms:
            return []

        # Build FTS5 OR expression with exact quoted tokens to handle dots/hyphens safely
        fts_tokens = []
        for t in terms:
            safe = t.replace('"', "")
            if safe:
                fts_tokens.append(f'"{safe}"')
                if target_lang == "all" and safe in BILINGUAL_BRIDGE:
                    for b in BILINGUAL_BRIDGE[safe].split():
                        fts_tokens.append(f'"{b}"')
        fts_query = " OR ".join(dict.fromkeys(fts_tokens))

        where_clauses = ["pages_fts MATCH ?"]
        params: list[Any] = [fts_query]
        if target_lang in ("en", "es"):
            where_clauses.append("p.lang = ?")
            params.append(target_lang)
        if chapter is not None:
            where_clauses.append("p.chapter_num = ?")
            params.append(chapter)

        sql = f"""
            SELECT
                p.page_id, p.book_id, p.book_title, p.short_cite, p.lang,
                p.chapter_num, p.chapter_title, p.pdf_page, p.book_page,
                p.word_count, p.text,
                bm25(pages_fts, 0.0, 2.5, 1.0) AS bm25_score
            FROM pages_fts
            JOIN pages p ON p.id = pages_fts.rowid
            WHERE {' AND '.join(where_clauses)}
            ORDER BY bm25_score ASC
            LIMIT ?
        """
        params.append(max(25, top_k * 5))

        conn = self._connect()
        try:
            rows = conn.execute(sql, params).fetchall()
            # If strict language filter returned nothing, fall back to bilingual search
            if not rows and target_lang in ("en", "es"):
                return self.search_pages(query, top_k=top_k, lang="all", chapter=chapter)
        finally:
            conn.close()

        # Rerank candidates: combine BM25 rank + term coverage + exact number/box/phrase bonus
        q_norm = strip_accents(query.lower())
        num_tokens = [t for t in terms if any(c.isdigit() for c in t)]
        scored: list[dict[str, Any]] = []
        for r in rows:
            txt_norm = strip_accents((r["chapter_title"] + " " + r["text"]).lower())
            matched_terms = sum(1 for t in terms if t in txt_norm)
            coverage = matched_terms / max(len(terms), 1)
            num_bonus = sum(0.35 for nt in num_tokens if nt in txt_norm)
            # Check bigram hits from query
            bigrams = [f"{terms[i]} {terms[i+1]}" for i in range(len(terms) - 1)]
            bigram_bonus = sum(0.45 for bg in bigrams if bg in txt_norm)
            # Lower BM25 is better (negative values in SQLite FTS5)
            bm25_val = float(r["bm25_score"])
            combined_score = (-bm25_val) + (coverage * 6.0) + num_bonus + bigram_bonus

            cite = (
                f"[{r['short_cite']}, Ch. {r['chapter_num']} ({r['chapter_title']}), "
                f"Book p. {r['book_page']} / PDF p. {r['pdf_page']}]"
                if r["lang"] == "en"
                else f"[{r['short_cite']}, Cap. {r['chapter_num']} ({r['chapter_title']}), "
                f"Pág. libro {r['book_page']} / PDF p. {r['pdf_page']}]"
            )
            scored.append(
                {
                    "score": round(combined_score, 3),
                    "coverage": round(coverage, 3),
                    "citation": cite,
                    "page_id": r["page_id"],
                    "lang": r["lang"],
                    "book_title": r["book_title"],
                    "short_cite": r["short_cite"],
                    "chapter_num": r["chapter_num"],
                    "chapter_title": r["chapter_title"],
                    "book_page": r["book_page"],
                    "pdf_page": r["pdf_page"],
                    "text": r["text"],
                }
            )

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def format_context_block(self, hits: list[dict[str, Any]], max_chars_per_hit: int = 1800) -> str:
        if not hits:
            return "(No matching passages retrieved from the local GIM 3e index.)"
        parts = []
        for i, h in enumerate(hits, 1):
            excerpt = h["text"][:max_chars_per_hit].strip()
            parts.append(f"--- SOURCE {i}: {h['citation']} ---\n{excerpt}")
        return "\n\n".join(parts)


def ask_grounded_llm(
    rag: GIMCitationRAG,
    question: str,
    endpoint: str,
    model: str,
    api_key: str = "ollama",
    top_k: int = 4,
    lang: str = "auto",
) -> dict[str, Any]:
    hits = rag.search_pages(question, top_k=top_k, lang=lang)
    ctx = rag.format_context_block(hits)
    q_lang = detect_query_lang(question) if lang == "auto" else lang

    sys_prompt = (
        "You are gim-llm, an expert innovation management coach grounded in "
        "J. Christopher Westland's Global Innovation Management (3rd Edition) and "
        "Gestión Global de la Innovación (3.ª edición). Answer using the verified "
        "book passages provided below, citing exact book & PDF page numbers in brackets "
        "(e.g., [GIM 3e (EN), Ch. 9, Book p. 185 / PDF p. 191]). Never invent figures, "
        "tables, or page numbers not supported by the sources. Respond in "
        + ("Latin American Spanish." if q_lang == "es" else "English.")
    )
    user_prompt = (
        f"VERIFIED BOOK EXCERPTS:\n{ctx}\n\n"
        f"QUESTION:\n{question}\n\n"
        "Answer concisely and analytically with exact page citations."
    )

    url = endpoint.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    resp = httpx.post(
        url,
        headers=headers,
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.25,
            "max_tokens": 1200,
        },
        timeout=120.0,
    )
    resp.raise_for_status()
    data = resp.json()
    answer = data["choices"][0]["message"]["content"].strip()
    return {
        "question": question,
        "answer": answer,
        "citations": [h["citation"] for h in hits],
        "hits": hits,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="gim-llm Citation-RAG CLI")
    parser.add_argument("--db", default=str(DEFAULT_DB))
    parser.add_argument("--search", type=str, help="Pure local citation lookup (no LLM)")
    parser.add_argument("--ask", type=str, help="Ask gim-llm with automatic Citation-RAG")
    parser.add_argument("--chat", action="store_true", help="Interactive grounded chat")
    parser.add_argument("--lang", default="auto", choices=["auto", "en", "es", "all"])
    parser.add_argument("--chapter", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument(
        "--endpoint",
        default=os.environ.get("GIM_LLM_BASE_URL", "http://localhost:11434/v1"),
        help="OpenAI-compatible endpoint (Ollama local: http://localhost:11434/v1)",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("GIM_LLM_MODEL", "gim-llm"),
        help="Model name on Ollama / OpenAI-compatible server",
    )
    parser.add_argument(
        "--api-key", default=os.environ.get("GIM_LLM_API_KEY", "ollama")
    )
    args = parser.parse_args()

    rag = GIMCitationRAG(args.db)

    if args.search:
        hits = rag.search_pages(
            args.search, top_k=args.top_k, lang=args.lang, chapter=args.chapter
        )
        for idx, h in enumerate(hits, 1):
            print(f"\n[{idx}] score={h['score']} cov={h['coverage']} {h['citation']}")
            snippet = h["text"][:450].replace("\n", " ")
            print(f"    {snippet}...")
        return

    if args.ask:
        res = ask_grounded_llm(
            rag,
            args.ask,
            endpoint=args.endpoint,
            model=args.model,
            api_key=args.api_key,
            top_k=args.top_k,
            lang=args.lang,
        )
        print(res["answer"])
        print("\nSources:")
        for c in res["citations"]:
            print("  -", c)
        return

    if args.chat:
        print(f"gim-llm Citation-RAG interactive chat ({args.model} @ {args.endpoint})")
        print("Type 'quit' to exit.\n")
        while True:
            try:
                q = input("You> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q or q.lower() in ("quit", "exit"):
                break
            res = ask_grounded_llm(
                rag,
                q,
                endpoint=args.endpoint,
                model=args.model,
                api_key=args.api_key,
                top_k=args.top_k,
                lang=args.lang,
            )
            print(f"\ngim-llm> {res['answer']}\n")
            print("Citations:")
            for c in res["citations"]:
                print("  •", c)
            print()
        return

    parser.print_help()


if __name__ == "__main__":
    main()
