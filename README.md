# `anahuac-LLM` — Bespoke Bilingual LLMs & Citation-RAG for `https://anahuac-agentes.com/`

Complete datasets, Unsloth rsLoRA training pipelines, standalone SQLite FTS5 **Citation-RAG** engines, **9-source official INEGI + `pulse-mexico.com` unified Mexican market database**, Chicago Dual-Titan Ollama deployment scripts, and the reprogrammed **`anahuac-agentes.com`** Six-Agents platform for **Universidad Anáhuac Mayab** (by J. Christopher Westland).

---

## 1. Trained Bilingual LoRA Models (`Qwen2.5-3B-Instruct` rsLoRA `r=32, alpha=64`)

Trained on Google Colab Tesla T4 GPUs (Unsloth 2026.12.8, assistant-only loss masking, `max_seq_length=2048`, 2 epochs), merged into 16-bit, exported to **`Q8_0`** (`3.29 GB`, deployed live on Chicago Dual-Titan) and **`Q4_K_M`** (`1.93 GB`), and paired with sub-15 ms local Citation-RAG databases on Hetzner:

| Model | Scope | Curated SFT Dataset | Colab T4 Eval Loss | Live Quantization on Chicago (`100.77.93.2:11434`) | Merged `Q8_0` SHA-256 |
|---|---|---:|---:|---|---|
| **`consumer-llm`** | 9 Official INEGI Datasets (2024–2026) + `pulse-mexico.com` / `MexicoConsumerPulse` + *GIM/GGI 3e* Preface & Ch. 1–6 | **2,288** (`2,152` train / `136` val; 4.828/5 fidelity) | **`0.9811`** (`train=0.9255`) | **`Q8_0`** (`3.75 GB` VRAM, pinned `keep_alive=-1`) | `b6dff6f753ef238fc7ceaeb057875fa310b20a8f1a2ebf73bdf2ef8dacfc2c1a` |
| **`gim-llm`** | Full 14 Chapters (632 bilingual EN+ES pages) of *Global Innovation Management 3e* & *Gestión Global de la Innovación 3e* | **1,984** (`1,871` train / `113` val; 4.78/5 fidelity) | **`1.3085`** (`train=1.0504`) | **`Q8_0`** (`3.75 GB` VRAM, pinned `keep_alive=-1`) | `6734433f70f524fca9ec7a1d21e948dc1b8f5e099b85d6402ac4188059e7ef0e` |

*(Raw multi-GB `.gguf` weights exceed GitHub's 100 MB file limit and are excluded via `.gitignore`; reproduce anytime via `train_both_consumer_and_gim_3b_colab.ipynb` or the 7B/3B bundles in `training_bundle/` and `consumer_llm/training_bundle/`.)*

---

## 2. Production Routing on `https://anahuac-agentes.com/`

| Anáhuac Mayab Agents | Chicago Primary Model | Local Hetzner Citation-RAG (<15 ms FTS5) | Verified Live Speed (`Hetzner -> Chicago`) |
|---|---|---|---|
| **Camila** (2.º) & **Valeria** (4.º) — Ideación | **`consumer-llm`** (`Q8_0` LoRA) | `consumer_llm/rag/consumer_citation_rag.db` (**3,543** cited INEGI + `pulse-mexico` + GIM Ch. 1–6 docs) + live `anahuac_opportunity_register.db` (`1,559` records) | Tavus SSE TTFT **`2.08–2.98s`** · Web Chat `~37–38s` (0 failovers) |
| **Diego** (2.º) & **Mateo** (4.º) — Coaching | **`gim-llm`** (`Q8_0` LoRA) | `rag/gim_citation_rag.db` (**632** bilingual GIM/GGI 3e pages) | Tavus SSE TTFT **`3.01–3.44s`** · Web Chat `~29s` (0 failovers) |
| **León** (2.º) & **Alex** (4.º) — Evaluadores Fase 2 | **`gim-llm`** (`Q8_0` LoRA, live voice/chat) | `rag/gim_citation_rag.db` + Private DB evaluations | DeepInfra `Qwen2.5-72B` + `gemma-4-26B` Vision for multi-pass video rubric grading & automatic failover |

---

## 3. Repository Structure

| Path | Description |
|---|---|
| `consumer_llm/` | Complete `consumer-llm` corpus (282 dossiers), curated bilingual SFT JSONLs (Unsloth/OpenAI, ShareGPT, Apple Silicon MLX), Unsloth Studio Data Recipes, multi-GPU training scripts, Ollama Modelfiles, and `rag/consumer_citation_rag.db` (**3,543** cited docs) |
| `corpus/`, `dataset/`, `rag/`, `training_bundle/`, `README_GIM_LLM.md` | Complete `gim-llm` 632-page corpus, curated bilingual SFT JSONLs (all 4 formats), `rag/gim_citation_rag.db` (**632** bilingual pages), and multi-GPU training + Ollama bundles |
| `inegi_unified_dataset/` | All 9 official 2024–2026 INEGI datasets (`ENIGH 2024`, `ENG 2025`, `Censos Económicos 2024`, `DENUE 2026` [32 states / 6.15M firms], `EMEC`, `IMCP`, `ENDUTIH 2025`, `ENCO`, `INPC`) + merged live `pulse-mexico.com` / `MexicoConsumerPulse` database (`inegi_mexico_market_master.db.gz` — decompress with `gunzip`), CCIF/SCIAN master CSV exports, and harvest/merge scripts |
| `anahuac_six_agents/` | Reprogrammed `https://anahuac-agentes.com/` FastAPI portal, `specialized_rag.py` FTS5 Citation-RAG router, Chicago Dual-Titan primary + DeepInfra automatic failover engine, Tavus FastSync persona updater, PDF Minuta generator, Phase 2 video pitch evaluator, and Section 9 E2E test suite |
| `scripts/` | End-to-end extraction, synthetic Q&A generation, LLM-as-a-Judge curation, verification, Colab GPU training (`run_all_colab_training.py`), and Chicago Ollama HTTP blob deployment (`push_ggufs_to_chicago_ollama.py`, `deploy_models_to_chicago.py`) |
| `train_both_consumer_and_gim_3b_colab.ipynb` | Unified 1-click Google Colab GPU notebook for training and exporting both `consumer-llm` and `gim-llm` (`Q8_0` + `Q4_K_M`) |

---

## 4. Environment Variables (Zero Hardcoded Secrets)

Before running deployment scripts in `anahuac_six_agents/` or `scripts/`, export your credentials:
```bash
export HETZNER_SSH_PASSWORD="..."
export DEEPINFRA_API_KEY="..."
export TAVUS_API_KEY="..."
export LORA_STAGE_URL="https://..."   # only when using temporary Colab transfer bridge
```

© J. Christopher Westland, todos los derechos reservados.
