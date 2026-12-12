# `anahuac-LLM` — Bespoke Bilingual LLMs, Unified INEGI + `pulse-mexico` Data, Citation-RAG & Chicago Dual-Titan Deployment for `https://anahuac-agentes.com/`

**Author:** J. Christopher Westland (`© J. Christopher Westland, todos los derechos reservados`)  
**Institution:** Universidad Anáhuac Mayab — Ruta de Emprendimiento · Ciclo `202710`  
**Live Portal:** https://anahuac-agentes.com/ (Hetzner CX23 `89.167.22.10:8090` + Chicago Dual-Titan Ollama `100.77.93.2:11434` over Tailscale + DeepInfra Serverless automatic failover)

This repository contains the complete end-to-end engineering stack for two specialized bilingual (**Latin American Spanish + English**) fine-tuned LLMs (**`consumer-llm`** and **`gim-llm`**), their curated datasets, standalone local **Citation-RAG** databases, the unified **9-source official INEGI + `pulse-mexico.com`** Mexican market intelligence database, multi-GPU / Unsloth Studio / Google Colab / Apple Silicon MLX / Ollama deployment kits, and the reprogrammed **`anahuac-agentes.com`** Six-Agents platform.

---

## 1. End-to-End Production Architecture

```mermaid
flowchart LR
    U["Anáhuac Mayab Students & Faculty<br/>https://anahuac-agentes.com/<br/>(6 Pull-Down Agents + Web Chat + PDF Minutas)"] --> H["Hetzner CX23 (89.167.22.10:8090)<br/>FastAPI + Persistent httpx Keep-Alive<br/>PII Redaction + 'Hazlo por mí' Guardrails"]
    T["6 Spanish Tavus CVI FastSync Avatars<br/>Camila, Valeria, Diego, Mateo, León, Alex<br/>(perception_model=off, sparrow-2)"] -->|"Direct Let's Encrypt SSE<br/>(Zero Cloudflare Buffering)"| H

    subgraph RAG["Sub-15 ms Local SQLite FTS5 Citation-RAG (Hetzner)"]
        R1["consumer_citation_rag.db<br/>3,543 cited docs<br/>(9 INEGI + pulse-mexico + GIM Ch. 1–6)"]
        R2["anahuac_opportunity_register.db<br/>1,559 live records (30-min harvester)"]
        R3["gim_citation_rag.db<br/>632 bilingual pages (GIM/GGI 3e Ch. 0–14)"]
    end

    H <--> R1
    H <--> R2
    H <--> R3

    H -->|"Primary via Tailscale<br/>(Warm HTTP/1.1 Pool)"| C["Chicago Dual-Titan Server (100.77.93.2:11434)<br/>Ollama · 24 GB VRAM (12.12 GB Pinned Forever)<br/>• Live Voice (ctx=2048): consumer-llm-q4 & gim-llm-q4 (2.31 GB ea)<br/>• Web Chat (ctx=4096): consumer-llm & gim-llm Q8_0 (3.75 GB ea)"]
    H -.->|"Automatic Failover +<br/>Phase 2 Multi-Pass Video & Vision"| D["DeepInfra Serverless API<br/>• Qwen/Qwen2.5-72B-Instruct<br/>• google/gemma-4-26B-A4B-it (Vision)"]
```

### Why Both LoRA Fine-Tuning *and* Specialized Citation-RAG Are Used Together
- **LoRA fine-tuning (`consumer-llm` & `gim-llm`)** permanently bakes in domain reasoning, Mexican Spanish coaching cadence, CCIF/SCIAN market framing, and Westland's innovation frameworks (*Five-Stage Innovation Workflow, 3×3/2×2 Feature Maps, Feature Subtraction, Morphological Box, Consumption Chains, Entrance Strategies, Agentic Enterprise*).
- **Local Citation-RAG (`consumer_citation_rag.db` & `gim_citation_rag.db`)** runs in **<15 ms** on Hetzner right before generation to supply verbatim official statistics, exact MXN spend totals, real scraped consumer complaints (`PAIN_0003`, `PAIN_0021`, `PAIN_0032`), and exact book chapter/page numbers—eliminating numerical drift and allowing instant data refreshes without GPU retraining.

---

## 2. Unified 9-Source Official INEGI + `pulse-mexico.com` Market Database (`inegi_unified_dataset/`)

Built via reproducible download, stream-aggregation, and LLM taxonomy classification scripts (`inegi_unified_dataset/scripts/`), uniting all **9 official 2024–2026 INEGI datasets** and live **`pulse-mexico.com` / `MexicoConsumerPulse`** consumer signals into one SQLite master database (`inegi_mexico_market_master.db.gz`, `21.55 MB` compressed / `70.41 MB` uncompressed, **25 tables + FTS5**) organized by **4-digit CCIF/COICOP product class** and **SCIAN industry code**:

| Pillar | Source | Scope & Verified Scale |
|---|---|---|
| **Demand (Household Purchases)** | **ENIGH 2024** | 5.69M purchase records · **$7.47T MXN** annualized spend · linked to income deciles, payment method (`forma_pag`), and retail channel (`lugar_comp`) |
| **Demand (Seasonality)** | **ENG 2025** | 1.92M year-round seasonal purchase records (`T1–T4`) |
| **Supply (Business Directory)** | **DENUE 2026** | All **32 Mexican states** (33 ZIPs stream-aggregated) · **6,148,247** active businesses · **989** 6-digit SCIAN classes (`84,545` state×size + `407,059` municipality×SCIAN rows) |
| **Supply (Structural Census)** | **Censos Económicos 2024** | National + all 32 states (33 ZIPs) · `50,551` state×SCIAN rows covering revenues, value added, employment, payment rails, and digital adoption |
| **Supply (Monthly Retail/Wholesale)** | **EMEC (2008–Sep 2026)** | Monthly commercial revenue, employment, and wage indices (`base 2018=100`) for Wholesale (SCIAN 43) and Retail (SCIAN 46) |
| **Macro Consumption** | **IMCP (2015–Sep 2026)** | `3,666` monthly rows across domestic (durable, semi-durable, non-durable, services) and imported private consumption |
| **E-Commerce & Digital Barriers** | **ENDUTIH 2025** | `57,810` sampled respondents = **39.15M** online buyers (**37.32%** of internet users), category shares, payment methods, and non-purchase barriers |
| **Consumer Sentiment** | **ENCO (2015–Nov 2026)** | Monthly Banxico/INEGI Consumer Confidence Index (ICC) and willingness to purchase durables/vehicles/housing |
| **Inflation & Price Basket** | **INPC (2015–2026 + live `CA55`–`CA72`)** | Monthly CPI history and live class-level inflation mapped to CCIF product classes |
| **Live Consumer Voice & Arbitrage** | **`pulse-mexico.com` / `MexicoConsumerPulse`** | **461** unique Reddit/Facebook/WhatsApp/X/Mercado Libre consumer pain points + **17** Mercado Libre failure-mode signals (100% mapped to 4-digit CCIF & 4-digit SCIAN) + **595** evaluated opportunities + **25** Mérida peer-city arbitrage benchmarks + **450** AMU cohort projects + **39** daily reports |

**Master Exports (`inegi_unified_dataset/exports/`):**
- `master_unified_by_product_class.csv` (57 enriched CCIF product classes)
- `master_unified_by_industry_scian.csv` (926 enriched SCIAN industries)
- `master_unified_long_facts.csv.gz` (**330,514** normalized cross-source fact rows)
- Per-pillar `fact_*.csv` tables, `dim_taxonomy_crosswalk.csv`, and Unsloth Studio profiles (`unsloth_studio_inegi_industry_profiles.jsonl` & `.csv`).

*(To restore the uncompressed SQLite master DB locally: `gunzip -k inegi_unified_dataset/inegi_mexico_market_master.db.gz`.)*

---

## 3. Curated Bilingual SFT Datasets & Citation-RAG Indices

Both training datasets were synthesized using DeepInfra `Qwen/Qwen2.5-72B-Instruct`, decontaminated & deduplicated programmatically (`0` schema errors, `0` meta-leakage), filtered by batched **LLM-as-a-Judge** curation, and exported in **all 4 formats**: OpenAI/Unsloth `messages` JSONL, ShareGPT JSONL, Apple Silicon `mlx_lm` JSONL, and Unsloth Studio CSVs + YAML Data Recipes.

| Metric | **`consumer-llm`** (`consumer_llm/`) | **`gim-llm`** (root `corpus/`, `dataset/`, `rag/`) |
|---|---|---|
| **Knowledge Scope** | All 9 INEGI datasets (2024–2026) + `pulse-mexico.com` + *GIM/GGI 3e* **Preface & Chapters 1–6** (`0` Ch. 7–14 leaks) + **37** fused GIM Ch. 1–6 × INEGI ideation bridges | All **632 pages** (Preface + Chapters 1–14 + Epilogue) of *Global Innovation Management (3rd Edition)* & *Gestión Global de la Innovación (3.ª edición)* |
| **Curated SFT Examples** | **2,288** (`2,152` train / `136` val) | **1,984** (`1,871` train / `113` val) |
| **Source Breakdown** | `1,362` INEGI+`pulse-mexico` + `889` GIM/GGI Ch. 0–6 + `37` fused cross-domain bridges (`856` grounded with `pulse-mexico` voice) | `451` LoRA body chunks across 14 chapters + cross-chapter synthesis + bilingual terminology bridges |
| **Language Balance** | `1,160` ES (50.7%) · `1,106` EN (48.3%) · `22` Bilingual | Balanced EN + Latin American Spanish |
| **Multi-Turn Coaching Dialogues** | `289` | Included across Workout & Case coaching dialogues |
| **LLM-as-a-Judge Quality** | **`4.828 / 5.0`** fidelity · **`4.877 / 5.0`** overall | **`4.78 / 5.0`** fidelity · **`4.88 / 5.0`** overall |
| **Standalone Local Citation-RAG DB** | `consumer_llm/rag/consumer_citation_rag.db` (**3,543** cited docs: 3,251 INEGI/`pulse` + 292 GIM Ch. 0–6 pages; **10/10** RAG benchmark, cross-domain retrieval balancing) | `rag/gim_citation_rag.db` (**632** bilingual EN+ES pages; **8/8** RAG benchmark) |
| **OpenAI-Compatible RAG Proxy** | `consumer_llm/rag/consumer_rag_server.py` (port `8096`) & `consumer_rag_cli.py` | `rag/gim_rag_server.py` (port `8095`) & `rag/gim_rag_cli.py` |

---

## 4. Google Colab T4 Unsloth rsLoRA Training & Merged GGUF Registry

Because Chicago's 2015 Dual GTX TITAN X cards (Maxwell, Compute Capability `5.2`) cannot run modern Unsloth/Triton/bitsandbytes (which require Compute Capability ≥ `7.0`), both LoRA models were trained end-to-end on a **Google Colab Tesla T4 GPU (`15,360 MiB`, Compute Cap `7.5`)** via `train_both_consumer_and_gim_3b_colab.ipynb` and `scripts/run_all_colab_training.py`:

- **Base Model:** `unsloth/Qwen2.5-3B-Instruct-bnb-4bit` (`3.1B` parameters, `59,867,136` trainable LoRA params = `1.90%`) — chosen specifically to merge cleanly within Colab's `12.7 GB` CPU RAM and run fast with **both `Q8_0` models permanently co-resident** inside Chicago's `24 GB` VRAM.
- **Training Configuration:** Unsloth `2026.12.8` (`import unsloth` first for full Triton patches & padding-free batching), rsLoRA `r=32, alpha=64` across all 7 linear projections (`q/k/v/o/gate/up/down_proj`), assistant-only loss masking (`train_on_responses_only`), `max_seq_length=2048`, `batch_size=2 × grad_accum=8` (effective batch `16`), `group_by_length=True`, `lr=2e-4` cosine schedule, `adamw_8bit`, **2 epochs**.
- **GGUF Merge & Export:** Merged LoRA weights into 16-bit and converted via `llama.cpp` to both **`Q8_0`** (`3.29 GB`, preserving full 8-bit LoRA accuracy) and **`Q4_K_M`** (`1.93 GB`), transferred via a temporary token-authenticated Hetzner HTTPS bridge (subsequently torn down and wiped), and pushed straight into Chicago Ollama (`100.77.93.2:11434`) over HTTP via `/api/blobs` + `/api/create` (`scripts/push_ggufs_to_chicago_ollama.py`, zero SSH required on Chicago).

### Verified Training Convergence & SHA-256 Artifact Registry

| Model | Train / Val Split | Steps (2 Epochs) | Epoch 1 `eval_loss` | Final `train_loss` | Final `eval_loss` | Train Time (T4) | Merged GGUF Artifacts & Verified SHA-256 |
|---|---|---:|---:|---:|---:|---:|---|
| **`consumer-llm`** | `2,152` / `136` | `270` | `1.010` | **`0.9255`** | **`0.9811`** | `46.9 min` | **`Q8_0`** (`3.29 GB`, **LIVE**): `b6dff6f753ef238fc7ceaeb057875fa310b20a8f1a2ebf73bdf2ef8dacfc2c1a`<br>**`Q4_K_M`** (`1.93 GB`): `de1963bcb6f1f98386dfc50f58bd3934122da965348ffba0fe68cb1a39b20926` |
| **`gim-llm`** | `1,871` / `113` | `234` | `1.348` | **`1.0504`** | **`1.3085`** | `41.5 min` | **`Q8_0`** (`3.29 GB`, **LIVE**): `6734433f70f524fca9ec7a1d21e948dc1b8f5e099b85d6402ac4188059e7ef0e`<br>**`Q4_K_M`** (`1.93 GB`): `52ff55dde0f215f8f7d3d38e3389415a3aeacb6733eb77f491335fcba89fe4a7` |

*(Raw multi-GB `.gguf` files exceed GitHub's 100 MB per-file limit and are excluded via `.gitignore`; reproduce anytime on Colab T4/L4/A100 or any RTX GPU using `train_both_consumer_and_gim_3b_colab.ipynb` or the 7B/3B bundles in `training_bundle/` and `consumer_llm/training_bundle/`.)*

---

## 5. Chicago Dual-Titan (`100.77.93.2:11434`) Benchmarks & Tuning

### Hardware Speed Audit & Why `3B Q8_0` Won Over `7B` and `3B Q4_K_M`
- **2015 Maxwell GTX TITAN X (2×12 GB = 24 GB VRAM) under Ollama `0.23.2`:**
  - Stock `qwen2.5:7b` (`Q4_K_M`, `4.92 GB`) topped out at `6.0–6.5 tok/s` (`5–9s` server-side Tavus TTFT and `36–41s` Web Chat timeouts).
  - Our merged **`3B Q8_0` LoRA** models achieved **`0.50–0.63s` warm direct TTFT** (`0.13–0.18s` prompt eval!) and **`5.81–7.80 tok/s`**—virtually matching `3B Q4_K_M` (`7.12–7.96 tok/s`) while preserving full 8-bit LoRA precision!
  - Both **`consumer-llm:latest` (`Q8_0`, `3.75 GB`)** and **`gim-llm:latest` (`Q8_0`, `3.75 GB`)** remain **100% co-resident in VRAM simultaneously (`7.50 GB / 24 GB`, `keep_alive=-1`, `expires_at: 2319-03-24`)** with zero eviction or cold reloads.
  - All 6 specialized variants (`consumer-llm`, `gim-llm`, `consumer-llm-q8`, `consumer-llm-q4`, `gim-llm-q8`, `gim-llm-q4`, plus `consumer-llm-7b` & `gim-llm-7b`) are installed on Chicago.

### Direct Chicago Ollama Benchmarks (All 4 Trained LoRA GGUFs)
| Model on Chicago (`100.77.93.2:11434`) | Quantization | VRAM Footprint | Warm TTFT | Prompt Eval | Generation Speed | Total (80 toks) |
|---|---|---:|---:|---:|---:|---:|
| **`consumer-llm` / `consumer-llm-q8`** *(LIVE)* | `Q8_0` | `3.75 GB` | **`0.63s`** | `0.18s` | `5.81 tok/s` | `14.54s` |
| `consumer-llm-q4` | `Q4_K_M` | `2.39 GB` | `0.47s` | `0.15s` | `7.12 tok/s` | `11.90s` |
| **`gim-llm` / `gim-llm-q8`** *(LIVE)* | `Q8_0` | `3.75 GB` | **`0.50s`** | `0.13s` | `7.80 tok/s` | `10.92s` |
| `gim-llm-q4` | `Q4_K_M` | `2.39 GB` | `0.54s` | `0.13s` | `7.96 tok/s` | `10.78s` |

---

## 6. Reprogrammed `https://anahuac-agentes.com/` Integration & Live Verification (`anahuac_six_agents/`)

All 6 Anáhuac Mayab agents and Tavus FastSync personas (`provision_six_tavus_personas.py --update`, leaving all sibling portals' protected personas untouched) were reprogrammed to route to **Chicago Dual-Titan primary + Hetzner Citation-RAG + automatic DeepInfra failover**:

| # | Agent | Role & Semester | Tavus Persona / Replica | Chicago Primary Models (Voice / Chat) | Local Hetzner Citation-RAG | Live Verified Speed (`Hetzner -> Chicago`) |
|---|---|---|---|---|---|---|
| 1 | **Camila** | Ideación · 2.º Sem. | `p66455923e54` (`Maya`) | **`consumer-llm-q4`** (Voice) / **`consumer-llm`** `Q8_0` (Chat) | `consumer_citation_rag.db` (`3,543`) + `anahuac_opportunity_register.db` (`1,559`) | Voice SSE TTFT **`0.96–1.13s`** Turn 2+ (`1.77s` T1) · 1st clause **`1.35–1.50s`** · total `4.0–5.8s` (0 failovers) |
| 2 | **Valeria** | Ideación · 4.º Sem. | `pe8f5d8b6a41` (`Anna`) | **`consumer-llm-q4`** (Voice) / **`consumer-llm`** `Q8_0` (Chat) | `consumer_citation_rag.db` (`3,543`) + `anahuac_opportunity_register.db` (`1,559`) | Same `consumer-llm-q4` low-patience voice stack; Web Chat citing `[pulse-mexico.com, PAIN_0021]` |
| 3 | **Diego** | Coaching · 2.º Sem. | `pef09aad7c61` (`Lucas`) | **`gim-llm-q4`** (Voice) / **`gim-llm`** `Q8_0` (Chat) | `gim_citation_rag.db` (`632` pp.) | Same `gim-llm-q4` low-patience voice stack; Web Chat `28.95s` applying Ch. 2 Feature Subtraction |
| 4 | **Mateo** | Coaching · 4.º Sem. | `pfb02ba2e086` (`Mateo`) | **`gim-llm-q4`** (Voice) / **`gim-llm`** `Q8_0` (Chat) | `gim_citation_rag.db` (`632` pp.) | Voice SSE TTFT **`1.16–1.17s`** Turn 2+ (`1.80s` T1) · 1st clause **`1.43–1.58s`** · total `4.3–5.6s` (0 failovers) |
| 5 | **León** | Evaluador Fase 2 · 2.º | `p30c9cdf51e8` (`Daniel`) | **`gim-llm-q4`** (Voice) / **`gim-llm`** `Q8_0` (Chat) | `gim_citation_rag.db` + Private DB | Live voice/chat on Chicago; 2–3 pass video rubric & Vision on DeepInfra (`4.0/5.00`, `delta=0.909`, `XLSX 9,391 B`, `Calib >= 80%`) |
| 6 | **Alex** | Evaluadora Fase 2 · 4.º | `pf55e61da1af` (`Audrey`) | **`gim-llm-q4`** (Voice) / **`gim-llm`** `Q8_0` (Chat) | `gim_citation_rag.db` + Private DB | Live voice/chat on Chicago; 2–3 pass video rubric & Vision on DeepInfra (with Chicago fallback) |

### Speed & Reliability Optimizations Implemented in `anahuac_six_agents/`
- **Dedicated Co-Resident Live-Voice LoRAs (`consumer-llm-q4` & `gim-llm-q4`, `num_ctx=2048`):** Both `Q4_K_M` voice models (`2.31 GB` each) stay permanently pinned in Chicago's `24 GB` VRAM alongside the `Q8_0` Web Chat models (`3.75 GB` each; **`12.12 GB / 24 GB`** total) — eliminating `num_ctx` reloads and KV-cache eviction between live voice and Web Chat.
- **Multi-Turn KV-Cache Prefix Preservation (`VOICE_TURN_PREFIX_CACHE`) & Selective Sub-25 ms FTS5 RAG (`VOICE_SEEN_CITES`):** Reconstructs exact prior enriched user turns across Tavus replays so Ollama achieves **90%+ KV-cache hits** on Turn 2+ (cutting Camila Turn 3 TTFT from **`4.45s` → `1.13s`** and Turn 2 TTFT from **`2.80s` → `0.96s`**), skips redundant `420 ms` legacy SQLite scans on voice, and deduplicates per-topic `<80 char` RAG facts.
- **Tavus FastSync `turn_taking_patience="low"` + Instant First-Clause TTS Trigger:** All 6 Tavus personas patched in-place (`perception_model="off"`, `tts_emotion_control=False`, `turn_taking_patience="low"`, `speculative_inference=False`, `max_tokens=95`), cutting `~0.6s` of silence wait; ultra-lean ~85-token `VOICE_COMPACT_PROMPTS` + grammatical early-opener comma-to-period streaming trigger Tavus TTS on token #3 (**`1.35–1.58s`** first clause; total reply `4.0–5.8s` instead of `11–28s`).
- **Persistent HTTP/1.1 Keep-Alive Pool (`httpx.Client`) & Startup/Room Pre-Warming (`prewarm_chicago_model`):** Eliminates repeated Tailscale TCP handshakes and keeps both `consumer-llm-q4` and `gim-llm-q4` KV-caches hot at boot and on `launch-room`.
- **Automatic DeepInfra Failover + Optional `VOICE_LLM_FAST_DEEPINFRA=1` Toggle:** Seamless failover to `Qwen/Qwen2.5-72B-Instruct` if Chicago is offline or exceeds strict TTFT/chat deadlines (`10s` Tavus SSE TTFT, `42s` Web Chat), direct DeepInfra routing for Phase 2 multi-pass video rubric + `gemma-4-26B` Vision, and an optional one-flag `VOICE_LLM_FAST_DEEPINFRA=1` toggle (~`0.55–0.65s` 1st-clause TTFT) for large live demos.
- **Full Section 9 Verification (`test_six_agents_spec9.py "https://anahuac-agentes.com"`):** **100% PASS** across live health/bootstrap, all 7 simulated student profiles, PII redaction, 3× *"hazlo por mí"* → Minuta B8 alert, institutional PDF Minuta download (`108 KB`), all 6 Tavus gateways + live SSE streaming, León Phase 2 double-pass evaluator + Excel export + calibration, and explicit-confirmation May 2027 purge guardrail (`HTTP 400`).

---

## 7. Repository Map

| Path | Contents |
|---|---|
| `README.md` | This master overview, training curves, SHA-256 GGUF registry, benchmarks, and deployment guide |
| `README_GIM_LLM.md` | Detailed `gim-llm` (632-page book) guide and multi-GPU commands |
| `consumer_llm/` | Complete `consumer-llm` corpus (`282` dossiers), curated SFT datasets (`2,288` rows in 4 formats), Unsloth Studio / NVIDIA / Colab / MLX / Ollama bundles, scripts, and `rag/consumer_citation_rag.db` (`3,543` docs) |
| `corpus/`, `dataset/`, `rag/`, `training_bundle/` | Complete `gim-llm` corpus, curated SFT datasets (`1,984` rows in 4 formats), `rag/gim_citation_rag.db` (`632` pages), and multi-GPU / Ollama bundles |
| `Global_Innovation_Management_3e.pdf` & `Gestion_Global_de_la_Innovacion_3e.pdf` | Source English & Latin American Spanish 3rd Edition books |
| `inegi_unified_dataset/` | Unified 9-source INEGI + `pulse-mexico.com` master database (`inegi_mexico_market_master.db.gz`), CCIF/SCIAN exports, and download/build/merge scripts |
| `anahuac_six_agents/` | Reprogrammed `https://anahuac-agentes.com/` FastAPI portal, `specialized_rag.py`, `agents_config.py`, `app.py`, `minuta_pdf_generator.py`, `video_pitch_evaluator.py`, `provision_six_tavus_personas.py`, `deploy_to_hetzner_six_agents.py`, `test_six_agents_spec9.py`, and frontend UI |
| `scripts/` | Extraction, synthetic Q&A generation, curation, RAG builders, verification, Colab GPU trainer (`run_all_colab_training.py`), and Chicago Ollama deployment (`push_ggufs_to_chicago_ollama.py`, `deploy_models_to_chicago.py`) |
| `train_both_consumer_and_gim_3b_colab.ipynb` | Unified 1-click Google Colab GPU notebook for training and exporting both `consumer-llm` and `gim-llm` (`Q8_0` + `Q4_K_M`) |

---

## 8. Quick Start & Environment Variables (Zero Hardcoded Secrets)

All scripts in this repository have been scrubbed of passwords, API keys, and temporary tokens. Export credentials via environment variables before running deployment or cloud scripts:

```bash
export HETZNER_SSH_PASSWORD="..."
export DEEPINFRA_API_KEY="..."
export TAVUS_API_KEY="..."
export LORA_STAGE_URL="https://..."   # optional: only when using temporary Colab transfer bridge
```

### Common Commands
```bash
# 1. Instant local Citation-RAG lookup (no GPU required, <20 ms)
python consumer_llm/rag/consumer_rag_cli.py --search "Feature Map suministro de agua 0441 ENIGH pulse-mexico"
python rag/gim_rag_cli.py --search "Sony Walkman feature subtraction Demand-Side 3x3 Feature Map"

# 2. Run local OpenAI-compatible Citation-RAG proxy gateways (ports 8095 & 8096)
uvicorn rag.gim_rag_server:app --host 127.0.0.1 --port 8095
uvicorn rag.consumer_rag_server:app --app-dir consumer_llm --host 127.0.0.1 --port 8096

# 3. Verify curated datasets & Citation-RAG bundles
python scripts/05_verify_bundle.py
python consumer_llm/scripts/05_verify_consumer_bundle.py

# 4. Deploy anahuac-agentes.com to Hetzner & run Section 9 E2E verification
python anahuac_six_agents/deploy_to_hetzner_six_agents.py
python anahuac_six_agents/test_six_agents_spec9.py "https://anahuac-agentes.com"
```

---

`© J. Christopher Westland, todos los derechos reservados.`
