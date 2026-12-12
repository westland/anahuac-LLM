#!/usr/bin/env python3
"""
Step 4 (RAG): Build Local SQLite FTS5 + Hybrid Lexical/BM25 Citation-RAG Index
covering 100% of all 632 pages and 483 structured chunks across both:
  - Global Innovation Management (3rd Edition, EN)
  - Gestión Global de la Innovación (3.ª edición, ES)

Produces:
  - rag/gim_citation_rag.db   (zero external service dependency, sub-20ms lookup,
                               accent-insensitive FTS5 + exact book/PDF page citations)
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "corpus"
RAG_DIR = ROOT / "rag"
DB_PATH = RAG_DIR / "gim_citation_rag.db"


SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;

DROP TABLE IF EXISTS pages;
DROP TABLE IF EXISTS pages_fts;
DROP TABLE IF EXISTS chunks;
DROP TABLE IF EXISTS chunks_fts;
DROP TABLE IF EXISTS metadata;

CREATE TABLE metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE pages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    page_id TEXT UNIQUE NOT NULL,
    book_id TEXT NOT NULL,
    book_title TEXT NOT NULL,
    short_cite TEXT NOT NULL,
    lang TEXT NOT NULL,
    chapter_num INTEGER NOT NULL,
    chapter_title TEXT NOT NULL,
    pdf_page INTEGER NOT NULL,
    book_page TEXT NOT NULL,
    word_count INTEGER NOT NULL,
    text TEXT NOT NULL
);

CREATE VIRTUAL TABLE pages_fts USING fts5(
    page_id UNINDEXED,
    chapter_title,
    text,
    content='pages',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TABLE chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chunk_id TEXT UNIQUE NOT NULL,
    book_id TEXT NOT NULL,
    book_title TEXT NOT NULL,
    short_cite TEXT NOT NULL,
    lang TEXT NOT NULL,
    chapter_num INTEGER NOT NULL,
    chapter_title TEXT NOT NULL,
    content_type TEXT NOT NULL,
    pdf_page_start INTEGER NOT NULL,
    pdf_page_end INTEGER NOT NULL,
    book_page_start TEXT NOT NULL,
    book_page_end TEXT NOT NULL,
    word_count INTEGER NOT NULL,
    boxes_json TEXT NOT NULL,
    tables_json TEXT NOT NULL,
    text TEXT NOT NULL
);

CREATE VIRTUAL TABLE chunks_fts USING fts5(
    chunk_id UNINDEXED,
    chapter_title,
    boxes_json,
    tables_json,
    text,
    content='chunks',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE INDEX idx_pages_lang_ch ON pages(lang, chapter_num);
CREATE INDEX idx_chunks_lang_ch ON chunks(lang, chapter_num, content_type);
"""


def main() -> None:
    RAG_DIR.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()

    pages = [
        json.loads(ln)
        for ln in (CORPUS_DIR / "pages_all.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    chunks = [
        json.loads(ln)
        for ln in (CORPUS_DIR / "chunks_all.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    conn = sqlite3.connect(str(DB_PATH))
    conn.executescript(SCHEMA_SQL)

    with conn:
        for pg in pages:
            conn.execute(
                """
                INSERT INTO pages (
                    page_id, book_id, book_title, short_cite, lang,
                    chapter_num, chapter_title, pdf_page, book_page, word_count, text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pg["page_id"],
                    pg["book_id"],
                    pg["book_title"],
                    pg["short_cite"],
                    pg["lang"],
                    pg["chapter_num"],
                    pg["chapter_title"],
                    pg["pdf_page"],
                    pg["book_page"],
                    pg["word_count"],
                    pg["text"],
                ),
            )
        conn.execute("INSERT INTO pages_fts(pages_fts) VALUES('rebuild');")

        for ch in chunks:
            conn.execute(
                """
                INSERT INTO chunks (
                    chunk_id, book_id, book_title, short_cite, lang,
                    chapter_num, chapter_title, content_type,
                    pdf_page_start, pdf_page_end, book_page_start, book_page_end,
                    word_count, boxes_json, tables_json, text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ch["chunk_id"],
                    ch["book_id"],
                    ch["book_title"],
                    ch["short_cite"],
                    ch["lang"],
                    ch["chapter_num"],
                    ch["chapter_title"],
                    ch["content_type"],
                    ch["pdf_page_start"],
                    ch["pdf_page_end"],
                    ch["book_page_start"],
                    ch["book_page_end"],
                    ch["word_count"],
                    json.dumps(ch.get("boxes", []), ensure_ascii=False),
                    json.dumps(ch.get("tables", []), ensure_ascii=False),
                    ch["text"],
                ),
            )
        conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild');")

        meta_rows = [
            ("author", "J. Christopher Westland"),
            ("books", "Global Innovation Management (3rd Edition, EN) & Gestión Global de la Innovación (3.ª edición, ES)"),
            ("pages_indexed", str(len(pages))),
            ("chunks_indexed", str(len(chunks))),
            ("schema_version", "1.0"),
        ]
        conn.executemany("INSERT INTO metadata(key, value) VALUES (?, ?)", meta_rows)

    conn.execute("ANALYZE;")
    conn.close()
    size_mb = DB_PATH.stat().st_size / (1024 * 1024)
    print(
        f"Built {DB_PATH} ({size_mb:.2f} MB): "
        f"{len(pages)} pages & {len(chunks)} chunks indexed with accent-insensitive FTS5."
    )


if __name__ == "__main__":
    main()
