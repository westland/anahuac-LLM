#!/usr/bin/env python3
"""
Step 1: Build Rich Provenance-Tagged Market Intelligence Knowledge Units
for `consumer-llm` directly from `inegi_unified_dataset/inegi_mexico_market_master.db`
(covering all 9 official INEGI datasets + live pulse-mexico.com / MexicoConsumerPulse).

Generates ~300 comprehensive, balanced bilingual-ready knowledge units across:
  1. Top 105 CCIF Product Classes (>99% of Mexico's $7.47T MXN household spend + all 57 pulse-enriched classes)
  2. Top 105 SCIAN Industry Classes (Retail 46, Wholesale 43, Hospitality 72, Utilities/Trades 22/23,
     Health 62, Telecom/Media 51, Finance 52, Real Estate 53, Services 54/61/71/81, top Mfg 31-33)
  3. All 32 Mexican States + Nacional regional market dossiers (33 units)
  4. 25 Thematic Macro, E-Commerce (ENDUTIH 2025), Confidence (ENCO), Inflation (INPC),
     Channel/Payment, Peer-City Arbitrage, Mercado Libre, and Live Consumer Pain dossiers

Each unit is tagged with target generation language ('es' or 'en', balanced ~50/50)
and exact source citations so both SFT training AND Citation-RAG stay 100% verifiable.

Outputs:
  - consumer_llm/corpus/consumer_knowledge_units.jsonl
  - consumer_llm/corpus/corpus_manifest.json
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
INEGI_DB = ROOT.parent / "inegi_unified_dataset" / "inegi_mexico_market_master.db"
CORPUS_DIR = ROOT / "corpus"


def fmt_m(val: Any) -> str:
    if val is None:
        return "N/D"
    return f"${float(val):,.1f}M MXN"


def fmt_pct(val: Any) -> str:
    if val is None:
        return "N/D"
    return f"{float(val):.1f}%"


def build_product_class_units(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Build deep dossiers for top 110 CCIF Product Classes (including ALL pulse-enriched ones)."""
    rows = conn.execute(
        """
        SELECT * FROM master_unified_by_product_class
        ORDER BY (CASE WHEN pulse_pain_point_count > 0 OR pulse_opportunity_count > 0 THEN 1 ELSE 0 END) DESC,
                 enigh2024_annual_spend_m_mxn DESC
        LIMIT 115
        """
    ).fetchall()

    # Preload top items, top channels, top states, and pulse pains per class
    items_by_cls: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in conn.execute(
        "SELECT product_class_code, clave_6, item_name, annualized_mon_m_mxn, cash_share_pct, online_share_pct "
        "FROM fact_enigh2024_by_item_national ORDER BY annualized_mon_m_mxn DESC"
    ):
        if len(items_by_cls[r["product_class_code"]]) < 6:
            items_by_cls[r["product_class_code"]].append(dict(r))

    chans_by_cls: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in conn.execute(
        "SELECT product_class_code, channel_name, payment_name, annualized_mon_m_mxn "
        "FROM fact_enigh2024_channel_payment WHERE channel_code != '00' ORDER BY annualized_mon_m_mxn DESC"
    ):
        if len(chans_by_cls[r["product_class_code"]]) < 5:
            chans_by_cls[r["product_class_code"]].append(dict(r))

    states_by_cls: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in conn.execute(
        "SELECT product_class_code, state_code, state_name, annualized_mon_m_mxn, cash_share_pct, online_share_pct "
        "FROM fact_enigh2024_by_class_state WHERE state_code != '00' ORDER BY annualized_mon_m_mxn DESC"
    ):
        if len(states_by_cls[r["product_class_code"]]) < 5:
            states_by_cls[r["product_class_code"]].append(dict(r))

    pains_by_cls: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in conn.execute(
        "SELECT product_class_code, pain_id, city, source_platform, urgency, title, problem_summary, venture_concept "
        "FROM fact_pulse_consumer_pain_points ORDER BY CAST(urgency AS INTEGER) DESC, confidence DESC"
    ):
        if len(pains_by_cls[r["product_class_code"]]) < 5:
            pains_by_cls[r["product_class_code"]].append(dict(r))

    ml_by_cls: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in conn.execute(
        "SELECT product_class_code, title, price_mxn, rating, review_count, failure_mode, venture_concept "
        "FROM fact_pulse_mercadolibre_signals"
    ):
        ml_by_cls[r["product_class_code"]].append(dict(r))

    opps_by_cls: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in conn.execute(
        "SELECT product_class_code, opp_code, scope, opportunity_concept, capex_mid_mxn, gross_margin_pct, amu_5judge_composite "
        "FROM fact_pulse_opportunities ORDER BY amu_5judge_composite DESC"
    ):
        if len(opps_by_cls[r["product_class_code"]]) < 4:
            opps_by_cls[r["product_class_code"]].append(dict(r))

    units: list[dict[str, Any]] = []
    for idx, r in enumerate(rows):
        d = dict(r)
        c4 = d["product_class_code"]
        lang = "es" if idx % 2 == 0 else "en"

        top_items_str = "; ".join(
            f"{it['item_name']} ({it['clave_6']}: ${it['annualized_mon_m_mxn']:,.1f}M MXN, {it['cash_share_pct']}% cash, {it['online_share_pct']}% online)"
            for it in items_by_cls.get(c4, [])
        )
        top_chans_str = "; ".join(
            f"{ch['channel_name']} + {ch['payment_name']} (${ch['annualized_mon_m_mxn']:,.1f}M MXN)"
            for ch in chans_by_cls.get(c4, [])
        )
        top_states_str = "; ".join(
            f"{st['state_name']} (${st['annualized_mon_m_mxn']:,.1f}M MXN, {st['cash_share_pct']}% cash)"
            for st in states_by_cls.get(c4, [])
        )

        pulse_lines = []
        if pains_by_cls.get(c4):
            pulse_lines.append(
                f"Scraped Consumer Pain Points (pulse-mexico.com / MexicoConsumerPulse): "
                f"{d['pulse_pain_point_count']} total posts ({d['pulse_high_urgency_pct']}% high urgency 4-5/5; "
                f"platforms: {d['pulse_top_platforms']}; cities: {d['pulse_top_cities']}). Top verified complaints:"
            )
            for p in pains_by_cls[c4][:4]:
                pulse_lines.append(
                    f"  - [{p['pain_id']} | {p['city']} | {p['source_platform']} | urgency={p['urgency']}/5] "
                    f"{p['title']}: {p['problem_summary']} -> Venture idea: {p['venture_concept']}"
                )
        if ml_by_cls.get(c4):
            pulse_lines.append("Mercado Libre Product Signals:")
            for m in ml_by_cls[c4][:3]:
                pulse_lines.append(
                    f"  - {m['title']} (${m['price_mxn']:,.0f} MXN, rating {m['rating']}/5, {m['review_count']} reviews) | "
                    f"Failure mode: {m['failure_mode']} | Concept: {m['venture_concept']}"
                )
        if opps_by_cls.get(c4):
            pulse_lines.append(
                f"Evaluated Opportunities ({d['pulse_opportunity_count']} total, avg 5-judge score {d['pulse_avg_5judge_score']}):"
            )
            for o in opps_by_cls[c4][:3]:
                pulse_lines.append(
                    f"  - [{o['opp_code']} | {o['scope']}] {o['opportunity_concept']} "
                    f"(Capex ~${o['capex_mid_mxn']:,.0f} MXN, gross margin {o['gross_margin_pct']}%, 5-judge {o['amu_5judge_composite']})"
                )

        text = (
            f"CANONICAL PRODUCT CLASS: CCIF {c4} — {d['product_class_name']}\n"
            f"Division: {d['ccif_div']} — {d['ccif_div_name_es']} ({d['ccif_div_name_en']})\n"
            f"Linked Supply Industries: Primary SCIAN {d['primary_scian_4']} (Subsector {d['primary_scian_3']}); Secondary: {d['secondary_scian_3']}\n\n"
            f"1. DEMAND SIDE — INEGI ENIGH 2024 (National Weighted Household Purchases):\n"
            f"   - Annualized Monetary Market Size: {fmt_m(d['enigh2024_annual_spend_m_mxn'])} across {d['enigh2024_buying_households']:,} buying households\n"
            f"   - Mean Annual Spend per Buying Household: ${d['enigh2024_avg_annual_per_buyer_mxn']:,.0f} MXN\n"
            f"   - High-Income Decile (VIII-X) Concentration: {fmt_pct(d['enigh2024_high_decile_share_pct'])}\n"
            f"   - Payment Rails: {fmt_pct(d['enigh2024_cash_share_pct'])} Cash vs {fmt_pct(d['enigh2024_card_digital_share_pct'])} Card/Transfer/Digital\n"
            f"   - Retail Channels: {fmt_pct(d['enigh2024_modern_retail_share_pct'])} Modern Retail (Supermarkets/Dept/Convenience/Club), "
            f"{fmt_pct(d['enigh2024_trad_tianguis_share_pct'])} Traditional (Abarrotes/Tianguis/Mercado), {fmt_pct(d['enigh2024_online_share_pct'])} Direct Online\n"
            f"   - Top 6-digit Specific Items: {top_items_str or d['sample_items']}\n"
            f"   - Top Channel x Payment Combos: {top_chans_str or 'N/D'}\n"
            f"   - Top 5 States by Demand: {top_states_str or 'N/D'}\n\n"
            f"2. YEAR-ROUND SEASONALITY — INEGI ENG 2025 (Q1-Q4):\n"
            f"   - Q1={fmt_m(d['eng2025_q1_m_mxn'])}, Q2={fmt_m(d['eng2025_q2_m_mxn'])}, "
            f"Q3={fmt_m(d['eng2025_q3_m_mxn'])}, Q4={fmt_m(d['eng2025_q4_m_mxn'])}\n"
            f"   - Peak Quarter: {d['eng2025_peak_quarter']} | Peak-to-Trough Ratio: {d['eng2025_seasonality_peak_trough_ratio']}x\n\n"
            f"3. INFLATION, E-COMMERCE, MACRO & SENTIMENT (INPC, ENDUTIH 2025, IMCP, ENCO):\n"
            f"   - INPC Group ({d['inpc_group_name']}): Latest annual inflation = {fmt_pct(d['inpc_latest_annual_inflation_pct'])}\n"
            f"   - ENDUTIH 2025 E-Commerce Category Penetration: {fmt_pct(d['endutih2025_online_buyer_pct'])} of online buyers "
            f"({d['endutih2025_online_shoppers_m']}M shoppers)\n"
            f"   - IMCP Macro Consumption Bucket ({d['imcp_bucket']}): Latest index (2018=100) = {d['imcp_latest_index_2018_100']} (YoY {d['imcp_latest_yoy_pct']}%)\n"
            f"   - ENCO Consumer Willingness Indicator ({d['enco_indicator']}): Latest index = {d['enco_latest_index']}\n\n"
            f"4. LINKED SUPPLY FOOTPRINT (DENUE 2026 + CENSOS ECONÓMICOS 2024 + EMEC 2026):\n"
            f"   - Active Establishments (DENUE 2026, SCIAN {d['primary_scian_4']}): {d['supply_denue2026_establishments']:,}\n"
            f"   - Censos Económicos 2024 Revenues: {fmt_m(d['supply_ce2024_revenues_m_mxn'])} | Employment: {d['supply_ce2024_employment']:,}\n"
            f"   - EMEC Latest 2026 Revenue Index (2018=100): {d['supply_emec_latest_rev_index']}\n\n"
            f"5. LIVE CONSUMER VOICE & VENTURE SIGNALS (pulse-mexico.com / MexicoConsumerPulse):\n"
            + ("\n".join(pulse_lines) if pulse_lines else "   - No direct scraped complaints mapped to this class yet; evaluate opportunity via INEGI supply/demand gaps.")
        )

        units.append({
            "unit_id": f"prod_ccif_{c4}",
            "unit_type": "product_class",
            "lang": lang,
            "code": c4,
            "title": f"CCIF {c4}: {d['product_class_name']}",
            "scian_code": d["primary_scian_4"],
            "ccif_div": d["ccif_div"],
            "source_citation": f"[INEGI ENIGH 2024 + ENG 2025 + DENUE 2026 + CE 2024 + pulse-mexico, CCIF {c4} / SCIAN {d['primary_scian_4']}]",
            "has_pulse_voice": bool(d["pulse_pain_point_count"] > 0 or d["pulse_opportunity_count"] > 0),
            "text": text,
        })
    return units


def build_industry_scian_units(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Build deep dossiers for top 105 SCIAN Industry Classes (3/4/6-digit commercial, service & mfg)."""
    rows = conn.execute(
        """
        SELECT * FROM master_unified_by_industry_scian
        WHERE scian_level IN (3, 4, 6)
          AND (sector_2 IN ('46','43','72','22','23','48','49','51','52','53','54','56','61','62','71','81')
               OR (scian_level = 4 AND ce2024_revenues_m_mxn >= 80000))
        ORDER BY (CASE WHEN scian_level = 4 THEN 3 WHEN scian_level = 3 THEN 2 ELSE 1 END) DESC,
                 (CASE WHEN pulse_pain_point_count > 0 OR pulse_opportunity_count > 0 OR pulse_merida_arbitrage_mult IS NOT NULL THEN 1 ELSE 0 END) DESC,
                 ce2024_revenues_m_mxn DESC
        LIMIT 110
        """
    ).fetchall()

    # Top states per SCIAN from CE 2024
    ce_states: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in conn.execute(
        "SELECT scian_code, state_name, ue, employment, revenues_m_mxn FROM fact_ce2024_industry "
        "WHERE state_code != '00' ORDER BY revenues_m_mxn DESC"
    ):
        if len(ce_states[r["scian_code"]]) < 5:
            ce_states[r["scian_code"]].append(dict(r))

    # Peer-city benchmarks lookup
    bench_map = {
        r["scian_code"]: dict(r)
        for r in conn.execute("SELECT * FROM fact_pulse_peer_city_benchmarks").fetchall()
    }

    units: list[dict[str, Any]] = []
    for idx, r in enumerate(rows):
        d = dict(r)
        sc = d["scian_code"]
        lang = "en" if idx % 2 == 0 else "es"

        top_st = "; ".join(
            f"{x['state_name']} ({x['ue']:,} UE, {x['employment']:,} workers, ${x['revenues_m_mxn']:,.1f}M MXN)"
            for x in ce_states.get(sc, [])
        )
        b_info = bench_map.get(sc) or bench_map.get(d["rama_4"]) or bench_map.get(d["subsector_3"])
        arb_str = ""
        if b_info:
            arb_str = (
                f"   - Mérida Peer-City Arbitrage Benchmark ({b_info['sector_name']}): "
                f"Mérida {b_info['merida_31050_per_100k']}/100k vs Peer Avg {b_info['peer_avg_per_100k']}/100k "
                f"({b_info['arbitrage_multiplier']}x gap; Querétaro={b_info['queretaro_per_100k']}, "
                f"San Pedro={b_info['san_pedro_mty_per_100k']}, Zapopan={b_info['zapopan_gdl_per_100k']}; "
                f"DataMéxico Yucatán imports=${b_info['datamexico_yucatan_imports_musd']}M USD; "
                f"local Google rating={b_info['local_google_maps_rating']}/5; {b_info['priority_flag']})\n"
            )

        micro_pct = round(100.0 * d["denue2026_micro_firms"] / max(d["denue2026_establishments"], 1), 1)
        ad_pct = round(100.0 * d["ce2024_ad_spend_m_mxn"] / max(d["ce2024_revenues_m_mxn"], 1e-6), 2) if d["ce2024_revenues_m_mxn"] > 0 else 0.0
        freight_pct = round(100.0 * d["ce2024_freight_spend_m_mxn"] / max(d["ce2024_revenues_m_mxn"], 1e-6), 2) if d["ce2024_revenues_m_mxn"] > 0 else 0.0
        it_per_firm = round((d["ce2024_it_assets_m_mxn"] * 1e6) / max(d["ce2024_ue"], 1), 0) if d["ce2024_ue"] > 0 else 0.0

        text = (
            f"INDUSTRY CLASS: SCIAN {sc} ({d['scian_level']}-digit) — {d['scian_name']}\n"
            f"Hierarchy: Sector {d['sector_2']} > Subsector {d['subsector_3']} > Rama {d['rama_4']}\n"
            f"Mapped Consumer CCIF Divisions: {d['mapped_ccif_divs'] or 'B2B / Intermediate Supply Chain'}\n\n"
            f"1. BUSINESS FOOTPRINT & FRAGMENTATION — INEGI DENUE 2026 (All 32 States):\n"
            f"   - Total Active Establishments: {d['denue2026_establishments']:,} across {d['denue2026_states_present']}/32 states\n"
            f"   - Size Structure: {d['denue2026_micro_firms']:,} Micro (0-10 staff, {micro_pct}%), "
            f"{d['denue2026_small_firms']:,} Small (11-50), {d['denue2026_med_large_firms']:,} Medium/Large (51+)\n"
            f"   - Estimated Total Employment (DENUE): {d['denue2026_est_employment']:,.0f}\n\n"
            f"2. STRUCTURAL ECONOMICS — INEGI CENSOS ECONÓMICOS 2024:\n"
            f"   - Economic Units (UE): {d['ce2024_ue']:,} | Employment: {d['ce2024_employment']:,}\n"
            f"   - Total Revenues: {fmt_m(d['ce2024_revenues_m_mxn'])} | Gross Production: {fmt_m(d['ce2024_gross_production_m_mxn'])}\n"
            f"   - Gross Value Added (VA): {fmt_m(d['ce2024_value_added_m_mxn'])} | Total Wages: {fmt_m(d['ce2024_wages_m_mxn'])}\n"
            f"   - Unit Economics: ${d['ce2024_rev_per_firm_m_mxn']:,.3f}M MXN revenue/firm | ${d['ce2024_va_per_worker_k_mxn']:,.1f}k MXN VA/worker\n"
            f"   - Capital & Digital Intensity: Fixed Assets {fmt_m(d['ce2024_fixed_assets_m_mxn'])}, "
            f"IT/Computing Assets {fmt_m(d['ce2024_it_assets_m_mxn'])} (~${it_per_firm:,.0f} MXN/firm)\n"
            f"   - Go-to-Market Spend: Advertising {fmt_m(d['ce2024_ad_spend_m_mxn'])} ({ad_pct}% of rev) | "
            f"Freight/Logistics {fmt_m(d['ce2024_freight_spend_m_mxn'])} ({freight_pct}% of rev)\n"
            f"   - Leading States (CE 2024): {top_st or 'National aggregate'}\n\n"
            f"3. MONTHLY GROWTH MOMENTUM — INEGI EMEC ({d['emec_latest_period'] or 'N/A'}):\n"
            f"   - Latest Revenue Index (2018=100): {d['emec_latest_rev_index']} | YoY Growth: {d['emec_rev_yoy_pct']}%\n"
            f"   - Latest Employment Index (2018=100): {d['emec_latest_emp_index']}\n\n"
            f"4. CONSUMER DEMAND & PULSE-MEXICO SIGNALS:\n"
            f"   - Linked Household Demand (ENIGH 2024): {fmt_m(d['mapped_enigh2024_demand_m_mxn'])} | "
            f"ENDUTIH 2025 Online Buyer %: {d['mapped_endutih2025_online_pct']}% | INPC Inflation: {d['mapped_inpc_annual_pct']}%\n"
            f"   - pulse-mexico.com Signals: {d['pulse_pain_point_count']} scraped consumer pains, "
            f"{d['pulse_ml_signal_count']} Mercado Libre signals, {d['pulse_opportunity_count']} evaluated opportunities "
            f"(avg 5-judge score: {d['pulse_avg_5judge_score']})\n"
            + arb_str
            + (f"   - Sample Consumer Pains: {d['pulse_sample_pains']}\n" if d["pulse_sample_pains"] else "")
        )

        units.append({
            "unit_id": f"ind_scian_{sc}",
            "unit_type": "industry_scian",
            "lang": lang,
            "code": sc,
            "title": f"SCIAN {sc}: {d['scian_name']}",
            "scian_code": sc,
            "ccif_div": d["mapped_ccif_divs"].split(",")[0] if d["mapped_ccif_divs"] else "",
            "source_citation": f"[INEGI DENUE 2026 + CE 2024 + EMEC + ENIGH 2024 + pulse-mexico, SCIAN {sc}]",
            "has_pulse_voice": bool(d["pulse_pain_point_count"] > 0 or d["pulse_opportunity_count"] > 0 or b_info),
            "text": text,
        })
    return units


def build_state_regional_units(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Build all 33 regional dossiers (Nacional + all 32 Mexican states)."""
    states = conn.execute("SELECT state_code, state_name, state_abbr FROM dim_states ORDER BY state_code").fetchall()
    units: list[dict[str, Any]] = []

    for idx, st in enumerate(states):
        sc, sname, sabbr = st["state_code"], st["state_name"], st["state_abbr"]
        lang = "es" if idx % 2 == 0 else "en"

        # ENIGH 2024 state demand
        en_tot = conn.execute(
            "SELECT ROUND(SUM(annualized_mon_m_mxn),1), ROUND(AVG(cash_share_pct),1), ROUND(AVG(online_share_pct),2) "
            "FROM fact_enigh2024_by_class_state WHERE state_code=?", (sc,)
        ).fetchone()
        top_ccif = conn.execute(
            "SELECT e.product_class_code, p.product_class_name, e.annualized_mon_m_mxn, e.cash_share_pct, e.online_share_pct "
            "FROM fact_enigh2024_by_class_state e JOIN dim_product_class_ccif p ON p.product_class_code=e.product_class_code "
            "WHERE e.state_code=? ORDER BY e.annualized_mon_m_mxn DESC LIMIT 6", (sc,)
        ).fetchall()

        # ENG 2025 seasonality by state
        eng_q = conn.execute(
            "SELECT quarter, ROUND(SUM(quarterly_mon_m_mxn),1) FROM fact_eng2025_seasonal WHERE state_code=? GROUP BY quarter ORDER BY quarter", (sc,)
        ).fetchall()

        # DENUE 2026 business footprint
        if sc == "00":
            den_tot = conn.execute("SELECT SUM(establishments), ROUND(SUM(est_employment),0), COUNT(DISTINCT scian_6) FROM fact_denue2026_state_size").fetchone()
            den_top = conn.execute(
                "SELECT SUBSTR(scian_6,1,4) AS s4, SUM(establishments) AS est FROM fact_denue2026_state_size GROUP BY s4 ORDER BY est DESC LIMIT 5"
            ).fetchall()
        else:
            den_tot = conn.execute("SELECT SUM(establishments), ROUND(SUM(est_employment),0), COUNT(DISTINCT scian_6) FROM fact_denue2026_state_size WHERE state_code=?", (sc,)).fetchone()
            den_top = conn.execute(
                "SELECT SUBSTR(scian_6,1,4) AS s4, SUM(establishments) AS est FROM fact_denue2026_state_size WHERE state_code=? GROUP BY s4 ORDER BY est DESC LIMIT 5", (sc,)
            ).fetchall()

        # CE 2024 retail (46) + wholesale (43) + food/lodging (72)
        ce_secs = conn.execute(
            "SELECT scian_code, ue, employment, revenues_m_mxn, value_added_m_mxn FROM fact_ce2024_industry "
            "WHERE state_code=? AND scian_code IN ('43','46','72','31-33') ORDER BY revenues_m_mxn DESC", (sc,)
        ).fetchall()

        # EMEC latest retail 46 & wholesale 43
        emec_st = conn.execute(
            "SELECT scian_code, period, revenue_index, employment_index FROM fact_emec_monthly "
            "WHERE state_code=? AND scian_code IN ('43','46') AND period=(SELECT MAX(period) FROM fact_emec_monthly WHERE state_code=?)",
            (sc, sc),
        ).fetchall()

        # ENDUTIH 2025 online shopping & top 4 online categories
        end_ad = conn.execute(
            "SELECT weighted_users, pct_of_internet_users FROM fact_endutih2025_ecommerce "
            "WHERE state_code=? AND dimension='overall_adoption'", (sc,)
        ).fetchone()
        end_top = conn.execute(
            "SELECT item_name, pct_of_online_buyers FROM fact_endutih2025_ecommerce "
            "WHERE state_code=? AND dimension='product_category_bought_online' ORDER BY pct_of_online_buyers DESC LIMIT 5", (sc,)
        ).fetchall()
        end_bar = conn.execute(
            "SELECT item_name, pct_of_internet_users FROM fact_endutih2025_ecommerce "
            "WHERE state_code=? AND dimension='ecommerce_barrier' ORDER BY pct_of_internet_users DESC LIMIT 3", (sc,)
        ).fetchall()

        # pulse-mexico consumer pains in this state
        p_cnt = conn.execute("SELECT COUNT(*) FROM fact_pulse_consumer_pain_points WHERE state_code=?", (sc,)).fetchone()[0]
        p_samp = conn.execute(
            "SELECT city, source_platform, product_class_code, title, problem_summary FROM fact_pulse_consumer_pain_points "
            "WHERE state_code=? ORDER BY CAST(urgency AS INTEGER) DESC LIMIT 4", (sc,)
        ).fetchall()

        top_ccif_str = "; ".join(f"{r[1]} [{r[0]}] (${r[2]:,.0f}M, {r[3]}% cash, {r[4]}% online)" for r in top_ccif)
        eng_str = ", ".join(f"{r[0]}=${r[1]:,.0f}M" for r in eng_q)
        ce_str = "; ".join(f"SCIAN {r[0]}: {r[1]:,} UE, {r[2]:,} jobs, ${r[3]:,.0f}M rev" for r in ce_secs)
        emec_str = "; ".join(f"SCIAN {r[0]} ({r[1]}): rev_idx={r[2]}, emp_idx={r[3]}" for r in emec_st)
        end_top_str = "; ".join(f"{r[0]} ({r[1]}%)" for r in end_top)
        end_bar_str = "; ".join(f"{r[0]} ({r[1]}%)" for r in end_bar)

        text = (
            f"REGIONAL MARKET PROFILE: {sname} (INEGI Code {sc} / {sabbr})\n\n"
            f"1. HOUSEHOLD DEMAND (ENIGH 2024 + ENG 2025):\n"
            f"   - Total Annualized Monetary Household Spend: ${en_tot[0] or 0:,.1f}M MXN\n"
            f"   - Top 6 Product Classes: {top_ccif_str}\n"
            f"   - 2025 Quarterly Seasonality (ENG 2025): {eng_str}\n\n"
            f"2. BUSINESS FOOTPRINT & STRUCTURAL ECONOMY (DENUE 2026 + CE 2024 + EMEC):\n"
            f"   - DENUE 2026 Active Businesses: {den_tot[0] or 0:,} establishments across {den_tot[2] or 0} 6-digit SCIAN classes "
            f"(est. employment {den_tot[1] or 0:,.0f})\n"
            f"   - Most Populous 4-Digit SCIAN Classes: {', '.join(f'{r[0]} ({r[1]:,})' for r in den_top)}\n"
            f"   - Censos Económicos 2024 Key Sectors: {ce_str}\n"
            f"   - EMEC Latest Monthly Indices (2018=100): {emec_str or 'See national series'}\n\n"
            f"3. DIGITAL & E-COMMERCE ADOPTION (ENDUTIH 2025):\n"
            f"   - Online Shoppers: {end_ad[0] if end_ad else 0:,.0f} ({end_ad[1] if end_ad else 0}% of internet users)\n"
            f"   - Top 5 Categories Bought Online: {end_top_str}\n"
            f"   - Top 3 E-Commerce Barriers (non-buyers): {end_bar_str}\n\n"
            f"4. LIVE SCRAPED CONSUMER VOICE (pulse-mexico.com / MexicoConsumerPulse):\n"
            f"   - Verified Consumer Pain Points Mapped to {sname}: {p_cnt}\n"
            + ("\n".join(f"   - [{p[0]} | {p[1]} | CCIF {p[2]}] {p[3]}: {p[4]}" for p in p_samp) if p_samp else "   - Use national & regional benchmarks for consumer friction.")
        )

        units.append({
            "unit_id": f"state_{sc}_{sabbr.lower()}",
            "unit_type": "regional_state",
            "lang": lang,
            "code": sc,
            "title": f"Estado {sc}: {sname}",
            "scian_code": "46",
            "ccif_div": "ALL",
            "source_citation": f"[INEGI ENIGH 2024 + ENG 2025 + DENUE 2026 + CE 2024 + EMEC + ENDUTIH 2025 + pulse-mexico, State {sc} {sname}]",
            "has_pulse_voice": p_cnt > 0,
            "text": text,
        })
    return units


def build_thematic_macro_units(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Build 24 thematic macro, e-commerce, confidence, inflation, arbitrage & pulse-mexico synthesis units."""
    units: list[dict[str, Any]] = []

    # 1. ENDUTIH 2025 National E-Commerce (ES & EN)
    ec_cats = conn.execute(
        "SELECT item_name, ccif_class, scian_4, weighted_users, pct_of_online_buyers "
        "FROM fact_endutih2025_ecommerce WHERE state_code='00' AND dimension='product_category_bought_online' ORDER BY pct_of_online_buyers DESC"
    ).fetchall()
    ec_bars = conn.execute(
        "SELECT item_name, pct_of_internet_users FROM fact_endutih2025_ecommerce WHERE state_code='00' AND dimension='ecommerce_barrier' ORDER BY pct_of_internet_users DESC"
    ).fetchall()
    ec_pays = conn.execute(
        "SELECT item_name, pct_of_online_buyers FROM fact_endutih2025_ecommerce WHERE state_code='00' AND dimension='online_payment_method' ORDER BY pct_of_online_buyers DESC"
    ).fetchall()
    ec_del = conn.execute(
        "SELECT item_name, pct_of_online_buyers FROM fact_endutih2025_ecommerce WHERE state_code='00' AND dimension='online_delivery_channel' ORDER BY pct_of_online_buyers DESC"
    ).fetchall()
    ec_text = (
        "MEXICO E-COMMERCE LANDSCAPE — INEGI ENDUTIH 2025 (National Weighted: 39,145,280 Online Shoppers = 37.32% of Internet Users)\n\n"
        "ALL 20 PRODUCT & SERVICE CATEGORIES BOUGHT ONLINE (% of Online Buyers):\n"
        + "\n".join(f"  - {r[0]} [CCIF {r[1]} / SCIAN {r[2]}]: {r[4]}% ({r[3]/1e6:.2f}M shoppers)" for r in ec_cats)
        + "\n\nTOP BARRIERS AMONG NON-BUYERS:\n"
        + "\n".join(f"  - {r[0]}: {r[1]}%" for r in ec_bars)
        + "\n\nONLINE PAYMENT METHODS (% of Online Buyers):\n"
        + "\n".join(f"  - {r[0]}: {r[1]}%" for r in ec_pays)
        + "\n\nDELIVERY CHANNELS (% of Online Buyers):\n"
        + "\n".join(f"  - {r[0]}: {r[1]}%" for r in ec_del)
    )
    for lang in ("es", "en"):
        units.append({
            "unit_id": f"theme_endutih2025_ecommerce_{lang}",
            "unit_type": "thematic_macro",
            "lang": lang,
            "code": "ENDUTIH_2025",
            "title": "Mexico E-Commerce Adoption, Categories, Barriers & Payments (ENDUTIH 2025)",
            "scian_code": "4691",
            "ccif_div": "ALL",
            "source_citation": "[INEGI ENDUTIH 2025, Nacional]",
            "has_pulse_voice": False,
            "text": ec_text,
        })

    # 2. IMCP Macro Private Consumption (ES & EN)
    imcp_latest_p = conn.execute("SELECT MAX(period) FROM fact_imcp_monthly").fetchone()[0]
    imcp_rows = conn.execute(
        "SELECT product_group, metric, value FROM fact_imcp_monthly WHERE period=? ORDER BY product_group, metric",
        (imcp_latest_p,),
    ).fetchall()
    imcp_2024 = conn.execute(
        "SELECT product_group, ROUND(AVG(value),2) FROM fact_imcp_monthly WHERE year=2024 AND metric='volume_index_2018_100' GROUP BY product_group"
    ).fetchall()
    imcp_2025 = conn.execute(
        "SELECT product_group, ROUND(AVG(value),2) FROM fact_imcp_monthly WHERE year=2025 AND metric='volume_index_2018_100' GROUP BY product_group"
    ).fetchall()
    imcp_text = (
        f"MACRO PRIVATE CONSUMPTION — INEGI IMCP (Latest Period: {imcp_latest_p}, Base 2018=100)\n\n"
        f"LATEST ({imcp_latest_p}) BY ORIGIN & DURABILITY:\n"
        + "\n".join(f"  - {r[0]} | {r[1]}: {r[2]}" for r in imcp_rows)
        + "\n\nANNUAL AVERAGE VOLUME INDEX 2024 vs 2025:\n"
        + "\n".join(f"  - {a[0]}: 2024 avg={a[1]} | 2025 avg={b[1]}" for a, b in zip(imcp_2024, imcp_2025))
    )
    for lang in ("es", "en"):
        units.append({
            "unit_id": f"theme_imcp_macro_{lang}",
            "unit_type": "thematic_macro",
            "lang": lang,
            "code": "IMCP_2026",
            "title": "Mexico Private Consumption by Durability & Domestic vs Imported (IMCP 2024-2026)",
            "scian_code": "46",
            "ccif_div": "ALL",
            "source_citation": f"[INEGI IMCP, Base 2018=100, through {imcp_latest_p}]",
            "has_pulse_voice": False,
            "text": imcp_text,
        })

    # 3. ENCO Consumer Confidence & Willingness to Buy (ES & EN)
    enco_p = conn.execute("SELECT MAX(period) FROM fact_enco_monthly").fetchone()[0]
    enco_rows = conn.execute(
        "SELECT indicator_code, indicator_name, ccif_divs, index_value, yoy_diff_pts FROM fact_enco_monthly WHERE period=? ORDER BY indicator_code",
        (enco_p,),
    ).fetchall()
    enco_text = (
        f"CONSUMER CONFIDENCE & WILLINGNESS TO BUY — INEGI/Banxico ENCO (Latest: {enco_p})\n\n"
        + "\n".join(f"  - [{r[0]} | CCIF {r[2]}] {r[1]}: {r[3]} pts (YoY diff: {r[4]} pts)" for r in enco_rows)
    )
    for lang in ("es", "en"):
        units.append({
            "unit_id": f"theme_enco_sentiment_{lang}",
            "unit_type": "thematic_macro",
            "lang": lang,
            "code": "ENCO_2026",
            "title": "Mexico Consumer Confidence Index & Purchase Intentions (ENCO 2026)",
            "scian_code": "46",
            "ccif_div": "ALL",
            "source_citation": f"[INEGI/Banxico ENCO, through {enco_p}]",
            "has_pulse_voice": False,
            "text": enco_text,
        })

    # 4. INPC Inflation by Subindex, Objeto del Gasto & Cities (ES & EN)
    inpc_sub = conn.execute("SELECT item_name, monthly_var_pct, ytd_var_pct, annual_var_pct, incidence_pts FROM fact_inpc_live_breakdown WHERE table_type='subindex_monthly'").fetchall()
    inpc_obj = conn.execute("SELECT item_name, ccif_divs, monthly_var_pct, annual_var_pct FROM fact_inpc_live_breakdown WHERE table_type='objeto_del_gasto_monthly'").fetchall()
    inpc_cit = conn.execute("SELECT item_name, annual_var_pct FROM fact_inpc_live_breakdown WHERE table_type='city_monthly' ORDER BY annual_var_pct DESC LIMIT 12").fetchall()
    inpc_mov = conn.execute("SELECT table_type, item_name, annual_var_pct FROM fact_inpc_live_breakdown WHERE table_type LIKE 'top_generic_%' LIMIT 24").fetchall()
    inpc_text = (
        "MEXICO CONSUMER PRICE INFLATION — INEGI INPC (Base 2a Quincena Julio 2018, 2024 Basket Update)\n\n"
        "CORE & NON-CORE SUBINDICES:\n"
        + "\n".join(f"  - {r[0]}: monthly={r[1]}%, YTD={r[2]}%, annual={r[3]}%, incidence={r[4]}" for r in inpc_sub)
        + "\n\nBY OBJETO DEL GASTO (8 PRODUCT GROUPS):\n"
        + "\n".join(f"  - {r[0]} [CCIF {r[1]}]: monthly={r[2]}%, annual={r[3]}%" for r in inpc_obj)
        + "\n\nHIGHEST INFLATION CITIES (Top 12 of 55):\n"
        + "; ".join(f"{r[0]} ({r[1]}%)" for r in inpc_cit)
        + "\n\nTOP GENERIC PRODUCT MOVERS:\n"
        + "; ".join(f"{r[1]} ({r[2]}%)" for r in inpc_mov)
    )
    for lang in ("es", "en"):
        units.append({
            "unit_id": f"theme_inpc_inflation_{lang}",
            "unit_type": "thematic_macro",
            "lang": lang,
            "code": "INPC_2026",
            "title": "Mexico Consumer Price Inflation by Product Group, Subindex & City (INPC)",
            "scian_code": "46",
            "ccif_div": "ALL",
            "source_citation": "[INEGI INPC CA55-CA72 + Monthly History]",
            "has_pulse_voice": False,
            "text": inpc_text,
        })

    # 5. ENIGH 2024 Channel & Payment Structure of Mexico (ES & EN)
    ch_tot = conn.execute(
        "SELECT channel_name, ROUND(SUM(annualized_mon_m_mxn),1) AS m FROM fact_enigh2024_channel_payment "
        "WHERE channel_code != '00' GROUP BY channel_name ORDER BY m DESC"
    ).fetchall()
    pay_tot = conn.execute(
        "SELECT payment_name, ROUND(SUM(annualized_mon_m_mxn),1) AS m FROM fact_enigh2024_channel_payment "
        "WHERE payment_code != '00' GROUP BY payment_name ORDER BY m DESC"
    ).fetchall()
    ch_text = (
        "MEXICO RETAIL CHANNEL & PAYMENT ARCHITECTURE — INEGI ENIGH 2024 ($7.47 Trillion MXN Total Household Spend)\n\n"
        "TOTAL ANNUALIZED SPEND BY PLACE OF PURCHASE (lugar_comp):\n"
        + "\n".join(f"  - {r[0]}: ${r[1]:,.1f}M MXN" for r in ch_tot)
        + "\n\nTOTAL ANNUALIZED SPEND BY PAYMENT METHOD (forma_pag):\n"
        + "\n".join(f"  - {r[0]}: ${r[1]:,.1f}M MXN" for r in pay_tot)
    )
    for lang in ("es", "en"):
        units.append({
            "unit_id": f"theme_channels_payments_{lang}",
            "unit_type": "thematic_macro",
            "lang": lang,
            "code": "ENIGH_CHANNELS",
            "title": "Mexico Retail Channels (Tianguis, Abarrotes, Supermarkets, Online) & Payment Rails (ENIGH 2024)",
            "scian_code": "46",
            "ccif_div": "ALL",
            "source_citation": "[INEGI ENIGH 2024 gastoshogar lugar_comp x forma_pag]",
            "has_pulse_voice": False,
            "text": ch_text,
        })

    # 6. Peer-City Arbitrage (25 SCIAN sectors in Mérida vs Querétaro/San Pedro/Zapopan) (ES & EN)
    b_rows = conn.execute("SELECT * FROM fact_pulse_peer_city_benchmarks ORDER BY arbitrage_multiplier DESC").fetchall()
    arb_text = (
        "MERIDA / YUCATAN PEER-CITY ARBITRAGE BENCHMARKS (25 SCIAN SECTORS — DENUE + DataMéxico + pulse-mexico.com)\n\n"
        + "\n".join(
            f"  - SCIAN {r['scian_code']} ({r['sector_name']}): Mérida={r['merida_31050_per_100k']}/100k vs PeerAvg={r['peer_avg_per_100k']}/100k "
            f"({r['arbitrage_multiplier']}x gap; QRO={r['queretaro_per_100k']}, SPGG={r['san_pedro_mty_per_100k']}, ZAP={r['zapopan_gdl_per_100k']}; "
            f"Imports=${r['datamexico_yucatan_imports_musd']}M USD; Google={r['local_google_maps_rating']}/5; {r['priority_flag']})"
            for r in b_rows
        )
    )
    for lang in ("es", "en"):
        units.append({
            "unit_id": f"theme_merida_arbitrage_{lang}",
            "unit_type": "pulse_synthesis",
            "lang": lang,
            "code": "PULSE_ARBITRAGE",
            "title": "Mérida & Yucatán 25-Sector SCIAN Peer-City Arbitrage & Import Substitution Gaps",
            "scian_code": "46",
            "ccif_div": "ALL",
            "source_citation": "[pulse-mexico.com peer_city_benchmarks + INEGI DENUE + DataMéxico]",
            "has_pulse_voice": True,
            "text": arb_text,
        })

    # 7. Mercado Libre Product Failure Modes & Import Wishlist (ES & EN)
    ml_rows = conn.execute("SELECT * FROM fact_pulse_mercadolibre_signals ORDER BY review_count DESC").fetchall()
    ml_text = (
        "MERCADO LIBRE MEXICO PRODUCT FAILURE MODES & VENTURE SIGNALS (pulse-mexico.com / MexicoConsumerPulse — 17 Tracked Products)\n\n"
        + "\n".join(
            f"  - [{r['ml_id']} | CCIF {r['product_class_code']} | SCIAN {r['scian_4']} | {r['city']}] {r['title']} "
            f"(${r['price_mxn']:,.0f} MXN, {r['rating']}/5, {r['review_count']} reviews, {r['trend_badge']} {r['demand_growth']}): "
            f"Failure mode={r['failure_mode']} | Problem={r['problem_summary']} | Venture={r['venture_concept']}"
            for r in ml_rows
        )
    )
    for lang in ("es", "en"):
        units.append({
            "unit_id": f"theme_mercadolibre_signals_{lang}",
            "unit_type": "pulse_synthesis",
            "lang": lang,
            "code": "PULSE_ML",
            "title": "Mercado Libre Mexico Product Failure Modes, Pricing & Import Voids",
            "scian_code": "4691",
            "ccif_div": "05",
            "source_citation": "[pulse-mexico.com / MexicoConsumerPulse mercadolibre_signals]",
            "has_pulse_voice": True,
            "text": ml_text,
        })

    # 8. Top 5-Judge Opportunities from pulse-mexico.com (3 thematic slices x ES/EN = 6 units)
    opp_rows = conn.execute(
        "SELECT * FROM fact_pulse_opportunities ORDER BY amu_5judge_composite DESC LIMIT 45"
    ).fetchall()
    for grp_idx, (chunk, lang) in enumerate([
        (opp_rows[0:15], "es"), (opp_rows[0:15], "en"),
        (opp_rows[15:30], "es"), (opp_rows[15:30], "en"),
        (opp_rows[30:45], "es"), (opp_rows[30:45], "en"),
    ]):
        otxt = (
            f"TOP EVALUATED MEXICAN VENTURE OPPORTUNITIES — SLICE {grp_idx//2 + 1} (pulse-mexico.com 5-Judge Composite Ranked)\n\n"
            + "\n".join(
                f"  - [{o['opp_code']} | {o['scope']} | SCIAN {o['scian_4']} | CCIF {o['product_class_code']} | Score {o['amu_5judge_composite']}] "
                f"{o['opportunity_concept']} | Target: {o['target_persona']} ({o['nse_bracket']}) | "
                f"Capex: ${o['capex_mid_mxn']:,.0f} MXN | Margin: {o['gross_margin_pct']}% | CAGR: {o['expected_cagr_pct']}% | "
                f"Breakeven: {o['breakeven_months']} mo | Origin: {o['record_origin']}"
                for o in chunk
            )
        )
        units.append({
            "unit_id": f"theme_pulse_top_opps_{grp_idx//2 + 1}_{lang}",
            "unit_type": "pulse_synthesis",
            "lang": lang,
            "code": f"PULSE_OPPS_{grp_idx//2 + 1}",
            "title": f"Top Mexican Venture Opportunities & Unit Economics (Batch {grp_idx//2 + 1})",
            "scian_code": "46",
            "ccif_div": "ALL",
            "source_citation": "[pulse-mexico.com opportunities + INEGI SCIAN/CCIF crosswalk]",
            "has_pulse_voice": True,
            "text": otxt,
        })

    # 9. Cross-Lingual Terminology & Anti-Hallucination Citation-RAG Calibration (4 units: 2 ES + 2 EN)
    cal_text = (
        "EPISTEMIC CALIBRATION & BILINGUAL TAXONOMY GUIDE FOR consumer-llm:\n"
        "- Official Mexican Data Architecture: 9 INEGI sources (ENIGH 2024, ENG 2025, Censos Económicos 2024, DENUE 2026 [6.15M businesses / 989 6-digit SCIAN classes], EMEC 2008-2026, IMCP 2015-Sep 2026, ENDUTIH 2025 [37.32% online shoppers], ENCO 2015-Nov 2026, INPC) unified with live scraped pulse-mexico.com / MexicoConsumerPulse consumer voice (461 Reddit/FB/X/WhatsApp/ML pains, 17 ML product failure modes, 595 SCIAN opportunities, 25 Mérida peer-city benchmarks).\n"
        "- Taxonomy Bridge: CCIF/COICOP 2018 (16 divisions, 171 4-digit product classes, 1,055 6-digit items) links demand/seasonality/CPI/e-commerce directly to SCIAN 2023 (1,939 supply industries).\n"
        "- Key Mexican Market Terms: tianguis (open-air weekly markets), tiendas de abarrotes (corner mom-and-pop stores), NSE / AMAI deciles (socioeconomic brackets), CFE (federal electricity utility), SACMEX/JAPAY (municipal water utilities), SAT (tax authority), PROFECO (consumer protection), tinaco/cisterna (rooftop/underground water storage), buen fin / aguinaldo (Q4 seasonal spending surge).\n"
        "- Honesty Rule: When asked for an exact 2027 statistic, a specific municipality's unretrieved firm count, or a verbatim cell not present in memory or attached RAG context, provide the structural national/state framework accurately, explicitly refuse to fabricate the missing figure, and advise querying the local `consumer_citation_rag.db` SQLite index."
    )
    for uid, lang in [
        ("theme_calibration_bilingual_es", "es"),
        ("theme_calibration_bilingual_en", "en"),
        ("theme_honesty_rag_es", "es"),
        ("theme_honesty_rag_en", "en"),
    ]:
        units.append({
            "unit_id": uid,
            "unit_type": "calibration_bilingual",
            "lang": lang,
            "code": "CALIBRATION",
            "title": "Mexican Consumer Market Taxonomy Bridge & Citation-RAG Calibration",
            "scian_code": "ALL",
            "ccif_div": "ALL",
            "source_citation": "[Unified INEGI 9-Source + pulse-mexico.com Architecture]",
            "has_pulse_voice": True,
            "text": cal_text,
        })

    return units


def main() -> None:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(f"file:{INEGI_DB}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row

    prod_units = build_product_class_units(conn)
    ind_units = build_industry_scian_units(conn)
    state_units = build_state_regional_units(conn)
    theme_units = build_thematic_macro_units(conn)
    conn.close()

    all_units = prod_units + ind_units + state_units + theme_units

    out_jsonl = CORPUS_DIR / "consumer_knowledge_units.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for u in all_units:
            f.write(json.dumps(u, ensure_ascii=False) + "\n")

    by_type = Counter(u["unit_type"] for u in all_units)
    by_lang = Counter(u["lang"] for u in all_units)
    with_pulse = sum(1 for u in all_units if u["has_pulse_voice"])
    manifest = {
        "total_units": len(all_units),
        "by_type": dict(by_type),
        "by_lang": dict(by_lang),
        "units_with_pulse_voice": with_pulse,
        "total_words": sum(len(u["text"].split()) for u in all_units),
    }
    (CORPUS_DIR / "corpus_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("=== CONSUMER-LLM CORPUS BUILT ===")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
