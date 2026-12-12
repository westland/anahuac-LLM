# Unified INEGI Mexico Consumer & Market Dataset (Organized by Industry & Product Class)

Single unified relational database (**`inegi_mexico_market_master.db`**, 68.3 MB) and standardized CSV/JSONL export suite integrating **all 9 official INEGI consumer, retail/wholesale, business-census, e-commerce, sentiment, and inflation datasets (2024–2026 releases)** organized across two bridged canonical taxonomies:

1. **Product Class Taxonomy (`CCIF / COICOP 2018`):** 16 divisions → **171** 4-digit product classes → **1,055** 6-digit specific items (`clave`).
2. **Industry Taxonomy (`SCIAN 2023 / 2018`):** **1,939** industries across 2-, 3-, 4-, 5-, and 6-digit levels (including all **989** active 6-digit DENUE classes across all 32 states).
3. **Explicit Crosswalk (`exports/dim_taxonomy_crosswalk.csv`):** Bridges every 4-digit CCIF Product Class directly to its primary supplying **SCIAN** retail/wholesale/service/manufacturing industries, **IMCP** durability bucket, **ENDUTIH 2025** online category, **ENCO** willingness-to-buy indicator, and **INPC** price group.

---

## Included Official INEGI Sources (100% Live Official Downloads)

| # | Dataset | Pillar | Official Release | Underlying Volume Processed |
|---|---|---|---|---|
| 1 | **ENIGH 2024** | Demand (Purchases, Channels, Payments, Deciles) | 2024 Nueva Serie | 91,414 sampled households (38.83M weighted), **5,688,570** purchase records, 1,055 item `clave`s |
| 2 | **ENG 2025** | Demand (Year-Round Q1–Q4 Seasonality) | 2025 (T1–T4) | **1,919,536** quarterly expenditure records across all 32 states |
| 3 | **Censos Económicos 2024** | Supply (Structural Revenues, VA, Jobs, Assets, IT/Ads/Freight) | 2024 (National + 32 states) | **50,551** State × SCIAN rows across 1,932 SCIAN definitions |
| 4 | **DENUE 2026** | Supply (Georeferenced Active Businesses by Size Bracket) | 2026 Bulk (All 32 states) | **6,148,247** active establishments → 84,545 State×SCIAN×Size rows + 407,059 Municipality×SCIAN rows |
| 5 | **EMEC** | Supply (Monthly Wholesale `43` & Retail `46` Indices) | 2008–2026 (Base 2018=100) | **27,000** monthly rows across 56 SCIAN branches + all 32 states |
| 6 | **IMCP** | Macro Private Consumption (Domestic/Imported × Durability) | 2015–Sep 2026 (Base 2018=100) | **3,666** monthly physical volume & YoY growth rows |
| 7 | **ENDUTIH 2025** | E-Commerce Adoption, 20 Product Categories, Barriers & Payments | 2025 | 57,810 respondents → **39.15M** online shoppers (**37.3%** of internet users) across all 32 states |
| 8 | **ENCO** | Consumer Confidence (ICC) & Willingness-to-Buy | 2015–Nov 2026 | **2,180** monthly indicator rows (ICC + durables, food/clothing, vacations, auto, home, savings) |
| 9 | **INPC** | Consumer Price Inflation by Product Group, Subindex & 55 Cities | 2015–2026 + Live `CA55`–`CA72` | 805 monthly historical rows + 129 live product-group/city/top-generic rows |
| 10 | **`pulse-mexico.com` / `MexicoConsumerPulse`** | Live Consumer Voice (Reddit, Facebook, WhatsApp, X/Twitter, Mercado Libre & Anáhuac Opportunities) | Oct–Dec 2026 Live Sync | **461** unique deduplicated consumer pain points + **17** Mercado Libre product signals + **595** SCIAN-tagged opportunities + **25** peer-city benchmarks + **450** student cohort projects + **39** daily intelligence reports |

---

## Primary Master Files (`exports/`)

- **`master_unified_by_product_class.csv`** — One unified wide row per **4-digit CCIF Product Class** (171 classes) joining ENIGH 2024 spend/deciles/payment/channels + ENG 2025 Q1–Q4 seasonality + INPC inflation + ENDUTIH 2025 online penetration + IMCP macro index + ENCO sentiment + linked SCIAN DENUE/CE 2024/EMEC supply footprint.
- **`master_unified_by_industry_scian.csv`** — One unified wide row per **SCIAN Industry Class** (1,939 industries) joining DENUE 2026 firm counts/size tiers + CE 2024 revenues/employment/value added/IT/advertising/freight + EMEC latest 2026 revenue/employment trends + linked CCIF consumer demand/e-commerce/inflation.
- **`master_unified_long_facts.csv.gz`** — One single standardized tidy fact table (**330,514 rows**, ~3.2 MB compressed) unifying all 9 INEGI datasets + `pulse-mexico.com` / `MexicoConsumerPulse` under one common schema.
- **`unsloth_studio_inegi_industry_profiles.jsonl` & `.csv`** — **1,450+** clean natural-language + quantitative profiles combining official INEGI metrics AND scraped Reddit/Facebook/Mercado Libre consumer pain voice per product class and SCIAN industry—ready to upload directly into **Unsloth Studio Data Recipes** or wire into **`gim-llm` Citation-RAG**!
- **Per-Pillar Normalized CSVs:** `fact_enigh2024_by_class_state.csv`, `fact_eng2025_seasonal_by_class.csv`, `fact_ce2024_by_scian_state.csv`, `fact_denue2026_by_scian_state.csv`, `fact_emec_monthly_by_scian_state.csv`, `fact_imcp_monthly_by_product_group.csv`, `fact_endutih2025_ecommerce_by_category.csv`, `fact_enco_monthly_confidence.csv`, `fact_inpc_live_by_product_class.csv`, `fact_inpc_monthly_history.csv`, `fact_pulse_consumer_pain_points.csv`, `fact_pulse_mercadolibre_signals.csv`, `fact_pulse_opportunities.csv`, `fact_pulse_peer_city_benchmarks.csv`, `dim_taxonomy_crosswalk.csv`.

---

## Quick SQL / Python Examples

```python
import sqlite3, pandas as pd
conn = sqlite3.connect("inegi_mexico_market_master.db")

# 1. Top 15 consumer product classes with demand, cash vs digital, seasonality, inflation & retail supply:
df_prod = pd.read_sql_query("""
    SELECT product_class_code, product_class_name, enigh2024_annual_spend_m_mxn,
           enigh2024_cash_share_pct, enigh2024_online_share_pct, eng2025_peak_quarter,
           inpc_latest_annual_inflation_pct, endutih2025_online_buyer_pct,
           primary_scian_4, supply_denue2026_establishments, supply_ce2024_revenues_m_mxn
    FROM master_unified_by_product_class
    ORDER BY enigh2024_annual_spend_m_mxn DESC
    LIMIT 15
""", conn)

# 2. Yucatán (state_code='31') demand + business supply for any product class or SCIAN:
df_yuc = pd.read_sql_query("""
    SELECT e.product_class_code, p.product_class_name, e.annualized_mon_m_mxn AS yuc_spend_m_mxn,
           e.cash_share_pct, e.online_share_pct, p.primary_scian_4
    FROM fact_enigh2024_by_class_state e
    JOIN dim_product_class_ccif p ON p.product_class_code = e.product_class_code
    WHERE e.state_code = '31'
    ORDER BY e.annualized_mon_m_mxn DESC
    LIMIT 15
""", conn)
```

## Reproducing or Refreshing

```powershell
& "C:\Users\chris\AppData\Local\Programs\Python\Python314\python.exe" scripts\01_download_inegi_sources.py
& "C:\Users\chris\AppData\Local\Programs\Python\Python314\python.exe" scripts\02_build_unified_inegi_dataset.py
& "C:\Users\chris\AppData\Local\Programs\Python\Python314\python.exe" scripts\04_merge_pulse_mexico.py
& "C:\Users\chris\AppData\Local\Programs\Python\Python314\python.exe" scripts\03_verify_inegi_unified.py
```
