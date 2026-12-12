# `consumer-llm` — Bilingual Mexican Market Intelligence LLM (LoRA + Citation-RAG Bundle)

Turnkey bilingual (**Latin American Spanish + English**) fine-tuning, Unsloth Studio Data Recipes, multi-GPU training (**NVIDIA CUDA + Google Colab + Apple Silicon Mac Studio MLX**), **Ollama `0.34.1+` `Q8_0`** deployment kit, and standalone local **Citation-RAG** engine uniting:

- **9 Official INEGI Datasets (2024–2026 live releases):** ENIGH 2024, ENG 2025, Censos Económicos 2024 (National + 32 states), DENUE 2026 (all 32 states / 6.15M businesses / 989 6-digit SCIAN classes), EMEC (2008–Sep 2026), IMCP (2015–Sep 2026), ENDUTIH 2025 (37.32% e-commerce), ENCO (2015–Nov 2026), and INPC (2015–2026 + live `CA55`–`CA72`).
- **Live Scraped Mexican Consumer Voice (`pulse-mexico.com` / `MexicoConsumerPulse`):** 461 unique Reddit/Facebook/WhatsApp/X/Mercado Libre consumer pain points, 17 Mercado Libre product failure-mode signals, 595 SCIAN-tagged opportunities, and 25 Mérida peer-city arbitrage benchmarks.
- **Ideation & Go-to-Market Spine (*Global Innovation Management 3e* & *Gestión Global de la Innovación 3e*, Preface + Chapters 1–6):** Five-Stage Innovation Workflow, 3×3/2×2 Feature Maps & Feature Subtraction, Business Models & Morphological Boxes, Service Platforms & Four-Shelf Commerce, Marketing/Logistics Consumption Chains, and Competitive Arena Entrance Strategies—plus fused cross-domain coaching examples linking Ch. 1–6 directly onto Mexican INEGI + `pulse-mexico.com` data.

---

## Folder Map

| Path | Purpose |
|---|---|
| `corpus/` | 282 provenance-tagged dossiers (`consumer_knowledge_units.jsonl`) spanning top CCIF product classes, SCIAN industries, all 32 states + Nacional, macro/e-commerce/CPI/confidence themes, and live `pulse-mexico` signals |
| `dataset/` | Curated, LLM-as-a-Judge filtered bilingual SFT datasets in OpenAI/Unsloth `messages` JSONL, ShareGPT JSONL, and Apple Silicon `mlx_lm` formats (`dataset_report.json`) |
| `rag/` | Standalone local SQLite FTS5 Citation-RAG DB (`consumer_citation_rag.db`, **3,543** cited records = 3,251 INEGI/pulse + 292 GIM/GGI Ch. 0–6 pages), CLI (`consumer_rag_cli.py`), and OpenAI-compatible FastAPI proxy (`consumer_rag_server.py` on port `8096`) |
| `training_bundle/unsloth_studio/` | No-code Unsloth Studio / Desktop guide, YAML Data Recipe blueprint, and seed/curated CSVs |
| `training_bundle/nvidia_unsloth/` | Turnkey Unsloth rsLoRA (`Qwen2.5-7B-Instruct` → `Q8_0` GGUF) script (`train_consumer_llm_unsloth.py`), Google Colab notebook, Linux & Windows NVIDIA setups |
| `training_bundle/apple_silicon_mlx/` | Turnkey Apple Silicon Mac Studio `mlx_lm.lora` → `mlx_lm.fuse` → `Q8_0` GGUF → Ollama pipeline |
| `training_bundle/ollama/` | `Modelfile.consumer-llm.q8`, `Modelfile.consumer-llm.q4`, Windows/Linux/macOS Ollama deploy + smoke-test scripts, and `llama-server --lora` script |

---

## Quick Start: LoRA Fine-Tuning OR Instant Zero-Training Citation-RAG

### A. Instant Local Citation-RAG (Zero Training Needed — Works with ANY Local Ollama Model Today!)
```bash
# Instant sub-20ms exact-citation lookup (no LLM needed):
python rag/consumer_rag_cli.py --search "suministro de agua 0441 tinacos dolores"

# Grounded Q&A using local Ollama (fine-tuned consumer-llm OR stock qwen2.5:7b / gemma4):
python rag/consumer_rag_cli.py --ask "Compare water-supply consumer pains vs ENIGH 2024 spend and DENUE 2026 firms."

# Drop-in OpenAI-compatible RAG gateway (Open WebUI, AnythingLLM, Tavus, or Anáhuac avatars):
uvicorn rag.consumer_rag_server:app --host 127.0.0.1 --port 8096
```

### B. Unsloth Studio / Desktop (No-Code UI)
See [`training_bundle/unsloth_studio/Consumer_LLM_Data_Recipe_Guide.md`](training_bundle/unsloth_studio/Consumer_LLM_Data_Recipe_Guide.md) — upload `dataset/consumer_llm_train_messages.jsonl` & `dataset/consumer_llm_val_messages.jsonl` onto `unsloth/Qwen2.5-7B-Instruct-bnb-4bit`, train 3 epochs (`r=32`, `alpha=64`), and export **`Q8_0` GGUF**.

### C. NVIDIA CLI (`westland-ultra9`, RTX 5060 Ti / 4090, `clawinc` Dual-Titan, RunPod)
```bash
cd training_bundle/nvidia_unsloth
bash setup_nvidia_linux.sh   # or .\setup_nvidia_windows.ps1 on Windows
source .venv_unsloth/bin/activate
python train_consumer_llm_unsloth.py \
    --train-file ../../dataset/consumer_llm_train_messages.jsonl \
    --val-file ../../dataset/consumer_llm_val_messages.jsonl \
    --output-dir ../../outputs/consumer-llm-qwen2.5-7b \
    --epochs 3 --batch-size 2 --grad-accum 8 --export-q4
```

### D. Google Colab / Apple Silicon Mac Studio
- **Colab:** Upload `training_bundle/nvidia_unsloth/train_consumer_llm_colab.ipynb` + train/val JSONLs and run all cells.
- **Mac Studio:** Run `bash training_bundle/apple_silicon_mlx/train_consumer_llm_mlx.sh`.

---

## Dataset Metrics Summary
<!-- CONSUMER_STATS_START -->
| Metric | Value |
|---|---:|
| **Total Curated SFT Examples** | **2,288** (`2,152` train / `136` val) |
| **INEGI (9 sources) + `pulse-mexico.com` Curated Examples** | **1,362** (from 1,690 raw → 1,597 filtered → 85.3% judge pass) |
| **GIM / GGI 3e Preface + Chapters 1–6 Curated Examples** | **889** (Ch. 0: 13, Ch. 1: 248, Ch. 2: 139, Ch. 3: 128, Ch. 4: 104, Ch. 5: 131, Ch. 6: 102, Ch. 1–6 synthesis: 24; **0** from Ch. 7–14) |
| **Fused GIM Ch. 1–6 × INEGI / `pulse-mexico` Ideation Bridges** | **37** |
| **Language Balance** | **1,160 ES** (50.7%) / **1,106 EN** (48.3%) / **22 Bilingual** (1.0%) |
| **Multi-Turn Coaching Dialogues** | **289** |
| **Examples Grounded with `pulse-mexico` Consumer Voice** | **856** |
| **Approx. Curated SFT Tokens** | **~889,477** |
| **Mean LLM-as-a-Judge Fidelity / Overall Score** | **4.828 / 5.0** fidelity · **4.877 / 5.0** overall |
| **Local Citation-RAG Database (`rag/consumer_citation_rag.db`)** | **3,543** cited records (3,251 INEGI/`pulse-mexico` + 292 GIM/GGI 3e Ch. 0–6 pages; **0** from Ch. 7–14) |
<!-- CONSUMER_STATS_END -->
