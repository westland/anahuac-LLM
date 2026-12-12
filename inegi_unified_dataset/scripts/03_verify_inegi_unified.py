#!/usr/bin/env python3
"""
Step 3: Forensic Verification, Macro-Reconciliation & Analytical Showcase
for `inegi_mexico_market_master.db` and unified CSV/JSONL exports.
"""

from __future__ import annotations

import gzip
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "inegi_mexico_market_master.db"
EXPORT_DIR = ROOT / "exports"


def main() -> None:
    failures: list[str] = []
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row

    print("=== 1. TABLE ROW COUNTS (ALL 9 OFFICIAL INEGI DATASETS) ===")
    tables = [
        "dim_states",
        "dim_industry_scian",
        "dim_product_class_ccif",
        "dim_product_items_6d",
        "fact_enigh2024_by_class_state",
        "fact_enigh2024_by_item_national",
        "fact_enigh2024_channel_payment",
        "fact_eng2025_seasonal",
        "fact_ce2024_industry",
        "fact_denue2026_state_size",
        "fact_denue2026_municipality",
        "fact_emec_monthly",
        "fact_imcp_monthly",
        "fact_endutih2025_ecommerce",
        "fact_enco_monthly",
        "fact_inpc_history",
        "fact_inpc_live_breakdown",
        "fact_pulse_consumer_pain_points",
        "fact_pulse_mercadolibre_signals",
        "fact_pulse_opportunities",
        "fact_pulse_peer_city_benchmarks",
        "fact_pulse_amu_cohort_projects",
        "fact_pulse_daily_reports",
        "master_unified_by_product_class",
        "master_unified_by_industry_scian",
    ]
    for t in tables:
        cnt = conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        print(f"  {t:38s}: {cnt:10,d} rows")
        if cnt == 0:
            failures.append(f"Empty table: {t}")

    print("\n=== 2. MACRO SANITY & RECONCILIATION CHECKS ===")
    # ENIGH 2024 total national annualized monetary spend
    enigh_tot = conn.execute(
        "SELECT ROUND(SUM(enigh2024_annual_spend_m_mxn), 1) FROM master_unified_by_product_class"
    ).fetchone()[0]
    print(f"  ENIGH 2024 total annualized household monetary spend: ${enigh_tot:,.1f} M MXN (~${enigh_tot/1e6:.2f} trillion MXN)")
    if not (3_000_000 <= enigh_tot <= 20_000_000):
        failures.append(f"Unexpected ENIGH total: {enigh_tot}")

    # ENG 2025 quarterly coverage
    eng_qs = conn.execute(
        "SELECT quarter, COUNT(DISTINCT product_class_code) AS cls_cnt, ROUND(SUM(quarterly_mon_m_mxn), 1) AS m_mxn "
        "FROM fact_eng2025_seasonal WHERE state_code='00' GROUP BY quarter ORDER BY quarter"
    ).fetchall()
    for r in eng_qs:
        print(f"  ENG 2025 {r['quarter']}: {r['cls_cnt']} product classes | ${r['m_mxn']:,.1f} M MXN")
    if len(eng_qs) < 4:
        failures.append(f"ENG 2025 missing quarters: {len(eng_qs)}")

    # DENUE 2026 national total businesses & states
    d_tot, d_st, d_s6 = conn.execute(
        "SELECT SUM(establishments), COUNT(DISTINCT state_code), COUNT(DISTINCT scian_6) FROM fact_denue2026_state_size"
    ).fetchone()
    print(f"  DENUE 2026 total: {d_tot:,} businesses across {d_st}/32 states & {d_s6} 6-digit SCIAN classes")
    if d_st != 32 or d_tot < 5_000_000:
        failures.append(f"DENUE mismatch: states={d_st}, total={d_tot}")

    # CE 2024 states covered
    ce_st = conn.execute(
        "SELECT COUNT(DISTINCT state_code) FROM fact_ce2024_industry WHERE state_code != '00'"
    ).fetchone()[0]
    ce_retail = conn.execute(
        "SELECT ue, employment, revenues_m_mxn FROM fact_ce2024_industry WHERE state_code='00' AND scian_code='46'"
    ).fetchone()
    print(f"  CE 2024 states covered: {ce_st}/32 | Retail (SCIAN 46): {ce_retail['ue']:,} UE, {ce_retail['employment']:,} workers, ${ce_retail['revenues_m_mxn']:,.1f} M MXN rev")
    if ce_st != 32:
        failures.append(f"CE 2024 states={ce_st}")

    # ENDUTIH 2025 online adoption headline
    end_head = conn.execute(
        "SELECT weighted_users, pct_of_internet_users FROM fact_endutih2025_ecommerce "
        "WHERE state_code='00' AND dimension='overall_adoption'"
    ).fetchone()
    print(f"  ENDUTIH 2025 online buyers: {end_head['weighted_users']:,.0f} ({end_head['pct_of_internet_users']}% of internet users)")

    # EMEC, IMCP, ENCO, INPC latest periods
    emec_p = conn.execute("SELECT MAX(period) FROM fact_emec_monthly").fetchone()[0]
    imcp_p = conn.execute("SELECT MAX(period) FROM fact_imcp_monthly").fetchone()[0]
    enco_p = conn.execute("SELECT MAX(period) FROM fact_enco_monthly").fetchone()[0]
    inpc_p = conn.execute("SELECT MAX(period) FROM fact_inpc_history").fetchone()[0]
    print(f"  Latest periods: EMEC={emec_p} | IMCP={imcp_p} | ENCO={enco_p} | INPC_hist={inpc_p}")
    if imcp_p < "2026-01":
        failures.append(f"IMCP missing 2026 data: latest={imcp_p}")

    print("\n=== 3. TOP 10 PRODUCT CLASSES (UNIFIED ACROSS ALL 9 DATASETS) ===")
    top_p = conn.execute(
        """
        SELECT product_class_code, product_class_name, enigh2024_annual_spend_m_mxn,
               enigh2024_cash_share_pct, enigh2024_online_share_pct, eng2025_peak_quarter,
               inpc_latest_annual_inflation_pct, endutih2025_online_buyer_pct,
               primary_scian_4, supply_denue2026_establishments
        FROM master_unified_by_product_class
        ORDER BY enigh2024_annual_spend_m_mxn DESC
        LIMIT 10
        """
    ).fetchall()
    for r in top_p:
        print(
            f"  [{r['product_class_code']}] {r['product_class_name'][:36]:36s} | "
            f"ENIGH=${r['enigh2024_annual_spend_m_mxn']:>9,.0f}M | cash={r['enigh2024_cash_share_pct']:4.1f}% | "
            f"peak={r['eng2025_peak_quarter']} | INPC={r['inpc_latest_annual_inflation_pct']}% | "
            f"SCIAN {r['primary_scian_4']} ({r['supply_denue2026_establishments']:,} firms)"
        )

    print("\n=== 4. TOP 10 RETAIL/SERVICE SCIAN 4-DIGIT INDUSTRIES (UNIFIED) ===")
    top_i = conn.execute(
        """
        SELECT scian_code, scian_name, denue2026_establishments, ce2024_revenues_m_mxn,
               emec_latest_rev_index, emec_rev_yoy_pct, mapped_ccif_divs, mapped_enigh2024_demand_m_mxn
        FROM master_unified_by_industry_scian
        WHERE scian_level = 4 AND sector_2 IN ('46','43','72')
        ORDER BY ce2024_revenues_m_mxn DESC
        LIMIT 10
        """
    ).fetchall()
    for r in top_i:
        print(
            f"  [{r['scian_code']}] {r['scian_name'][:38]:38s} | "
            f"DENUE={r['denue2026_establishments']:>8,d} | CE24=${r['ce2024_revenues_m_mxn']:>10,.0f}M | "
            f"EMEC={r['emec_latest_rev_index']} ({r['emec_rev_yoy_pct']}%) | CCIF={r['mapped_ccif_divs']}"
        )

    print("\n=== 4B. TOP 10 PRODUCT CLASSES BY LIVE PULSE-MEXICO CONSUMER PAIN SIGNALS ===")
    top_pulse = conn.execute(
        """
        SELECT product_class_code, product_class_name, enigh2024_annual_spend_m_mxn,
               pulse_pain_point_count, pulse_high_urgency_pct, pulse_ml_signal_count,
               pulse_opportunity_count, pulse_avg_5judge_score, primary_scian_4, supply_denue2026_establishments
        FROM master_unified_by_product_class
        WHERE pulse_pain_point_count > 0
        ORDER BY pulse_pain_point_count DESC, enigh2024_annual_spend_m_mxn DESC
        LIMIT 10
        """
    ).fetchall()
    for r in top_pulse:
        print(
            f"  [{r['product_class_code']}] {r['product_class_name'][:35]:35s} | "
            f"pains={r['pulse_pain_point_count']:3d} ({r['pulse_high_urgency_pct']:4.0f}% hi) | "
            f"ML={r['pulse_ml_signal_count']:2d} | opps={r['pulse_opportunity_count']:3d} | "
            f"ENIGH=${r['enigh2024_annual_spend_m_mxn']:>8,.0f}M | SCIAN {r['primary_scian_4']} ({r['supply_denue2026_establishments']:,})"
        )

    print("\n=== 5. FTS5 TAXONOMY SEARCH & EXPORT FILES CHECK ===")
    for q in ("farmacias OR medicamentos", "calzado", "supermercados", "tinaco OR apagones OR CFE"):
        hits = conn.execute(
            "SELECT entity_type, code, name FROM fts_taxonomy_search WHERE fts_taxonomy_search MATCH ? LIMIT 3",
            (q,),
        ).fetchall()
        print(f"  FTS '{q}': {[(h['entity_type'], h['code'], h['name'][:35]) for h in hits]}")
        if not hits:
            failures.append(f"FTS returned 0 hits for '{q}'")

    expected_exports = [
        "master_unified_by_product_class.csv",
        "master_unified_by_industry_scian.csv",
        "master_unified_long_facts.csv.gz",
        "dim_taxonomy_crosswalk.csv",
        "fact_enigh2024_by_class_state.csv",
        "fact_eng2025_seasonal_by_class.csv",
        "fact_ce2024_by_scian_state.csv",
        "fact_denue2026_by_scian_state.csv",
        "fact_emec_monthly_by_scian_state.csv",
        "fact_imcp_monthly_by_product_group.csv",
        "fact_endutih2025_ecommerce_by_category.csv",
        "fact_enco_monthly_confidence.csv",
        "fact_inpc_live_by_product_class.csv",
        "fact_inpc_monthly_history.csv",
        "fact_pulse_consumer_pain_points.csv",
        "fact_pulse_mercadolibre_signals.csv",
        "fact_pulse_opportunities.csv",
        "fact_pulse_peer_city_benchmarks.csv",
        "unsloth_studio_inegi_industry_profiles.jsonl",
        "unsloth_studio_inegi_profiles.csv",
    ]
    for fn in expected_exports:
        fp = EXPORT_DIR / fn
        if fp.exists() and fp.stat().st_size > 200:
            print(f"  [OK] exports/{fn:46s} ({fp.stat().st_size / (1024*1024):6.2f} MB)")
        else:
            failures.append(f"Missing/empty export: {fn}")

    conn.close()
    if failures:
        print("\n=== VERIFICATION FAILED ===")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    print("\n=== ALL INEGI UNIFIED DATASET CHECKS PASSED 100% ===")


if __name__ == "__main__":
    main()
