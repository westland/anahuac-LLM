#!/usr/bin/env python3
"""
Step 4 (RAG): Build Standalone Local Citation-RAG SQLite Database for `consumer-llm`
covering 100% of the 9 official INEGI datasets + live pulse-mexico.com /
MexicoConsumerPulse data + Global Innovation Management / Gestión Global de la
Innovación 3e Preface & Chapters 1-6 (292 pages; zero Ch. 7-14).

Indexes every single verifiable market-intelligence record with exact provenance:
  - All 171 CCIF Product Classes (ENIGH 2024 + ENG 2025 + INPC + ENDUTIH + IMCP + ENCO + SCIAN supply + pulse voice)
  - All 1,939 SCIAN Industry Classes (DENUE 2026 + CE 2024 + EMEC + linked CCIF demand + pulse signals)
  - All 33 Regional State Dossiers (Nacional + 32 states)
  - All 461 Scraped Consumer Pain Points (Reddit, Facebook, WhatsApp, X, Mercado Libre)
  - All 17 Mercado Libre Product Signals & Failure Modes
  - All 595 pulse-mexico.com Evaluated Opportunities
  - All 25 Mérida Peer-City Arbitrage Benchmarks
  - All Thematic Macro / E-Commerce / Confidence / Inflation / Channel Dossiers

Produces:
  - consumer_llm/rag/consumer_citation_rag.db   (accent-insensitive SQLite FTS5, sub-20ms lookup)
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
INEGI_DB = ROOT.parent / "inegi_unified_dataset" / "inegi_mexico_market_master.db"
GIM_PAGES_JSONL = ROOT.parent / "corpus" / "pages_all.jsonl"
CORPUS_JSONL = ROOT / "corpus" / "consumer_knowledge_units.jsonl"
RAG_DIR = ROOT / "rag"
DB_PATH = RAG_DIR / "consumer_citation_rag.db"

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;

DROP TABLE IF EXISTS documents;
DROP TABLE IF EXISTS documents_fts;
DROP TABLE IF EXISTS metadata;

CREATE TABLE metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT UNIQUE NOT NULL,
    doc_type TEXT NOT NULL,
    source_tag TEXT NOT NULL,
    citation TEXT NOT NULL,
    state_code TEXT NOT NULL,
    state_name TEXT NOT NULL,
    ccif_code TEXT NOT NULL,
    scian_code TEXT NOT NULL,
    title TEXT NOT NULL,
    text TEXT NOT NULL
);

CREATE VIRTUAL TABLE documents_fts USING fts5(
    doc_id UNINDEXED,
    title,
    ccif_code,
    scian_code,
    state_name,
    text,
    content='documents',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE INDEX idx_docs_type ON documents(doc_type, state_code);
CREATE INDEX idx_docs_codes ON documents(ccif_code, scian_code);
"""


def main() -> None:
    RAG_DIR.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()

    src = sqlite3.connect(f"file:{INEGI_DB}?mode=ro", uri=True)
    src.row_factory = sqlite3.Row

    docs: list[tuple[str, str, str, str, str, str, str, str, str, str]] = []
    seen_ids: set[str] = set()

    def add_doc(
        doc_id: str, doc_type: str, source_tag: str, citation: str,
        st_code: str, st_name: str, ccif: str, scian: str, title: str, text: str
    ) -> None:
        if doc_id in seen_ids:
            return
        seen_ids.add(doc_id)
        docs.append((doc_id, doc_type, source_tag, citation, st_code, st_name, ccif, scian, title, text))

    # 1. Load all 282 rich multi-source knowledge units first (product classes, industries, 33 states, macro/thematic)
    for ln in CORPUS_JSONL.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        u = json.loads(ln)
        if u["unit_type"] == "calibration_bilingual":
            continue
        if u["unit_type"] in ("thematic_macro", "pulse_synthesis") and u["lang"] == "en":
            continue  # Avoid duplicate bilingual copies of identical thematic cards in RAG
        st_c = u["code"] if u["unit_type"] == "regional_state" else "00"
        st_n = u["title"].split(":", 1)[-1].strip() if u["unit_type"] == "regional_state" else "Nacional"
        ccif = u["code"] if u["unit_type"] == "product_class" else u.get("ccif_div", "")
        scian = u.get("scian_code", "")
        add_doc(
            f"UNIT_{u['unit_id']}", u["unit_type"], "INEGI+PULSE_DOSSIER",
            u["source_citation"], st_c, st_n, ccif, scian, u["title"], u["text"]
        )

    # 2. Ensure ALL remaining 171 CCIF Product Classes are indexed (100% coverage)
    for r in src.execute("SELECT * FROM master_unified_by_product_class"):
        c4 = r["product_class_code"]
        did = f"UNIT_prod_ccif_{c4}"
        if did in seen_ids:
            continue
        txt = (
            f"Product Class CCIF {c4}: {r['product_class_name']} ({r['ccif_div_name_es']} / {r['ccif_div_name_en']}). "
            f"Sample items: {r['sample_items']}. ENIGH 2024 annualized household spend: ${r['enigh2024_annual_spend_m_mxn']:,.1f}M MXN "
            f"({r['enigh2024_buying_households']:,} buying households, cash={r['enigh2024_cash_share_pct']}%, "
            f"digital={r['enigh2024_card_digital_share_pct']}%, online={r['enigh2024_online_share_pct']}%). "
            f"ENG 2025 seasonality: Q1=${r['eng2025_q1_m_mxn']:,.1f}M, Q2=${r['eng2025_q2_m_mxn']:,.1f}M, "
            f"Q3=${r['eng2025_q3_m_mxn']:,.1f}M, Q4=${r['eng2025_q4_m_mxn']:,.1f}M (peak {r['eng2025_peak_quarter']}). "
            f"INPC ({r['inpc_group_name']}): {r['inpc_latest_annual_inflation_pct']}%. "
            f"Linked SCIAN {r['primary_scian_4']}: {r['supply_denue2026_establishments']:,} DENUE 2026 firms, "
            f"${r['supply_ce2024_revenues_m_mxn']:,.1f}M MXN CE 2024 revenues."
        )
        add_doc(
            f"CCIF_{c4}", "product_class", "INEGI_UNIFIED",
            f"[INEGI ENIGH 2024 + ENG 2025 + DENUE 2026 + CE 2024, CCIF {c4} / SCIAN {r['primary_scian_4']}]",
            "00", "Nacional", c4, r["primary_scian_4"], f"CCIF {c4}: {r['product_class_name']}", txt
        )

    # 3. Ensure ALL 1,939 SCIAN Industry Classes are indexed (100% coverage)
    for r in src.execute("SELECT * FROM master_unified_by_industry_scian"):
        sc = r["scian_code"]
        if f"UNIT_ind_scian_{sc}" in seen_ids:
            continue
        txt = (
            f"Industry SCIAN {sc} ({r['scian_level']}-digit): {r['scian_name']}. "
            f"DENUE 2026 (32 states): {r['denue2026_establishments']:,} active establishments "
            f"({r['denue2026_micro_firms']:,} micro, {r['denue2026_small_firms']:,} small, {r['denue2026_med_large_firms']:,} med/large; "
            f"present in {r['denue2026_states_present']}/32 states; est. employment {r['denue2026_est_employment']:,.0f}). "
            f"Censos Económicos 2024: {r['ce2024_ue']:,} UE, {r['ce2024_employment']:,} workers, "
            f"revenues=${r['ce2024_revenues_m_mxn']:,.1f}M MXN, value added=${r['ce2024_value_added_m_mxn']:,.1f}M MXN, "
            f"wages=${r['ce2024_wages_m_mxn']:,.1f}M MXN, IT assets=${r['ce2024_it_assets_m_mxn']:,.1f}M MXN. "
            f"EMEC ({r['emec_latest_period'] or 'N/A'}): rev_index={r['emec_latest_rev_index']} (YoY {r['emec_rev_yoy_pct']}%). "
            f"Mapped CCIF: {r['mapped_ccif_divs'] or 'B2B'} | pulse-mexico pains={r['pulse_pain_point_count']}, opps={r['pulse_opportunity_count']}."
        )
        add_doc(
            f"SCIAN_{sc}", "industry_scian", "INEGI_UNIFIED",
            f"[INEGI DENUE 2026 + CE 2024 + EMEC, SCIAN {sc}]",
            "00", "Nacional", r["mapped_ccif_divs"], sc, f"SCIAN {sc}: {r['scian_name']}", txt
        )

    # 4. Index ALL 461 Scraped pulse-mexico Consumer Pain Points individually (verbatim evidence!)
    for r in src.execute("SELECT * FROM fact_pulse_consumer_pain_points"):
        txt = (
            f"Consumer Pain Point [{r['pain_id']}] | Platform: {r['source_platform']} | "
            f"City/State: {r['city']} ({r['state_name']}) {r['colonia']} | Urgency: {r['urgency']}/5 | Sentiment: {r['sentiment']}.\n"
            f"Taxonomy: CCIF {r['product_class_code']} ({r['product_class_name']}) | SCIAN {r['scian_4']} ({r['scian_name']}) | Category: {r['raw_category']}.\n"
            f"Title: {r['title']}\n"
            f"Problem Summary: {r['problem_summary']}\n"
            f"Excerpt: {(r['content'] or '')[:600]}\n"
            f"Venture Concept: {r['venture_concept']} | Solution: {r['solution_summary']}"
        )
        add_doc(
            r["pain_id"], "pulse_consumer_pain", "PULSE_MEXICO",
            f"[pulse-mexico.com / MexicoConsumerPulse, {r['pain_id']}, {r['source_platform']}, {r['city']}, CCIF {r['product_class_code']} / SCIAN {r['scian_4']}]",
            r["state_code"], r["state_name"], r["product_class_code"], r["scian_4"],
            f"{r['title'][:90]} ({r['city']})", txt
        )

    # 5. Index ALL 17 Mercado Libre Product Signals individually
    for r in src.execute("SELECT * FROM fact_pulse_mercadolibre_signals"):
        txt = (
            f"Mercado Libre Signal [{r['ml_id']} / {r['mlm_id']}]: {r['title']} ({r['city']}, {r['state_name']}).\n"
            f"Price: ${r['price_mxn']:,.0f} MXN | Rating: {r['rating']}/5 ({r['review_count']} reviews) | Trend: {r['trend_badge']} {r['demand_growth']}.\n"
            f"Taxonomy: CCIF {r['product_class_code']} ({r['product_class_name']}) | SCIAN {r['scian_4']}.\n"
            f"Failure Mode: {r['failure_mode']} | Problem: {r['problem_summary']} | Venture Concept: {r['venture_concept']}"
        )
        add_doc(
            r["ml_id"], "pulse_mercadolibre", "PULSE_MEXICO_ML",
            f"[pulse-mexico.com Mercado Libre, {r['ml_id']}, CCIF {r['product_class_code']} / SCIAN {r['scian_4']}]",
            r["state_code"], r["state_name"], r["product_class_code"], r["scian_4"], r["title"], txt
        )

    # 6. Index ALL 595 pulse-mexico Evaluated Opportunities individually
    for r in src.execute("SELECT * FROM fact_pulse_opportunities"):
        txt = (
            f"Venture Opportunity [{r['opp_code']}] ({r['scope']} / {r['state_name']} | Origin: {r['record_origin']}): {r['opportunity_concept']}.\n"
            f"Taxonomy: SCIAN {r['scian_code_raw']} ({r['scian_name']}) | CCIF {r['product_class_code']} ({r['product_class_name']}).\n"
            f"Target Persona: {r['target_persona']} (NSE {r['nse_bracket']}) | Investment Tier: {r['investment_tier']} (Capex ~${r['capex_mid_mxn']:,.0f} MXN).\n"
            f"Economics: Gross Margin {r['gross_margin_pct']}% | Expected CAGR {r['expected_cagr_pct']}% | Breakeven {r['breakeven_months']} mo | 5-Judge Composite {r['amu_5judge_composite']}.\n"
            f"Customer Profile: {r['col1_customer_profile']} | Barriers/FODA: {r['col2_barriers_foda']}"
        )
        add_doc(
            r["opp_code"], "pulse_opportunity", "PULSE_MEXICO_OPP",
            f"[pulse-mexico.com Opportunity Register, {r['opp_code']}, {r['scope']}, SCIAN {r['scian_4']} / CCIF {r['product_class_code']}]",
            r["state_code"], r["state_name"], r["product_class_code"], r["scian_4"],
            f"{r['opp_code']}: {r['opportunity_concept'][:85]}", txt
        )

    # 7. Index ALL 25 Mérida Peer-City Arbitrage Benchmarks individually
    for r in src.execute("SELECT * FROM fact_pulse_peer_city_benchmarks"):
        sc = r["scian_code"]
        txt = (
            f"Peer-City Arbitrage Benchmark — SCIAN {sc}: {r['sector_name']} ({r['sector_category']}).\n"
            f"Mérida (31050): {r['merida_31050_per_100k']}/100k vs Peer Avg {r['peer_avg_per_100k']}/100k "
            f"(Querétaro {r['queretaro_per_100k']}, San Pedro Garza García {r['san_pedro_mty_per_100k']}, Zapopan {r['zapopan_gdl_per_100k']}).\n"
            f"Arbitrage Multiplier: {r['arbitrage_multiplier']}x | DataMéxico Yucatán Imports: ${r['datamexico_yucatan_imports_musd']}M USD | "
            f"Local Google Rating: {r['local_google_maps_rating']}/5 | Priority: {r['priority_flag']}."
        )
        add_doc(
            f"ARB_{sc}", "peer_arbitrage", "PULSE_ARBITRAGE",
            f"[pulse-mexico.com + INEGI DENUE + DataMéxico, Peer Arbitrage SCIAN {sc}, Mérida 31050]",
            "31", "Yucatán", "", sc, f"Arbitraje Mérida SCIAN {sc}: {r['sector_name']}", txt
        )

    src.close()

    # 8. Index ALL Preface + Chapters 1-6 pages (EN + ES = 292 pages) from Global Innovation Management 3e
    gim_pages_added = 0
    if GIM_PAGES_JSONL.exists():
        for ln in GIM_PAGES_JSONL.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            pg = json.loads(ln)
            ch_num = int(pg.get("chapter_num", -1))
            if not (0 <= ch_num <= 6):
                continue
            txt = (pg.get("text") or "").strip()
            if len(txt) < 40:
                continue
            lang = pg["lang"]
            cite = (
                f"[{pg['short_cite']}, Ch. {ch_num} ({pg['chapter_title']}), Book p. {pg['book_page']} / PDF p. {pg['pdf_page']}]"
                if lang == "en"
                else f"[{pg['short_cite']}, Cap. {ch_num} ({pg['chapter_title']}), Pág. libro {pg['book_page']} / PDF p. {pg['pdf_page']}]"
            )
            add_doc(
                f"GIM_{pg['page_id']}",
                "gim_ideation_ch1_6",
                f"GIM_3E_{lang.upper()}",
                cite,
                "00",
                "Global / Ideation",
                f"CH{ch_num:02d}",
                f"GIM_CH{ch_num:02d}",
                f"{pg['short_cite']} — {pg['chapter_title']} (p. {pg['book_page']})",
                txt,
            )
            gim_pages_added += 1

    dst = sqlite3.connect(str(DB_PATH))
    dst.executescript(SCHEMA_SQL)
    with dst:
        dst.executemany(
            "INSERT INTO documents (doc_id, doc_type, source_tag, citation, state_code, state_name, ccif_code, scian_code, title, text) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            docs,
        )
        dst.execute("INSERT INTO documents_fts(documents_fts) VALUES('rebuild');")
        dst.executemany(
            "INSERT INTO metadata(key, value) VALUES (?, ?)",
            [
                ("name", "consumer-llm Citation-RAG Index (9 INEGI Datasets + pulse-mexico.com + GIM/GGI 3e Ch. 1-6 Ideation)"),
                ("sources", "ENIGH 2024, ENG 2025, Censos Económicos 2024, DENUE 2026 (32 states), EMEC 2008-2026, IMCP 2015-2026, ENDUTIH 2025, ENCO 2015-2026, INPC 2015-2026, pulse-mexico.com / MexicoConsumerPulse, Global Innovation Management 3e & Gestión Global de la Innovación 3e (Preface + Ch. 1-6)"),
                ("documents_indexed", str(len(docs))),
                ("gim_ch0_6_pages_indexed", str(gim_pages_added)),
                ("schema_version", "1.1"),
            ],
        )
    dst.execute("ANALYZE;")
    dst.close()
    mb = DB_PATH.stat().st_size / (1024 * 1024)
    print(f"Built {DB_PATH} ({mb:.2f} MB): {len(docs):,} provenance-cited documents ({gim_pages_added} GIM/GGI Ch. 0-6 pages + {len(docs)-gim_pages_added:,} INEGI & pulse-mexico records).")


if __name__ == "__main__":
    main()
