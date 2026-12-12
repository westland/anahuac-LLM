# `gim-llm` — Bilingual Fine-Tuning, Unsloth Studio & Citation-RAG Bundle

Turnkey pipeline turning both editions of J. Christopher Westland's textbook into a single bilingual (**English + Latin American Spanish**) fine-tuned **`Qwen 2.5 7B Instruct`** model (`gim-llm`, exported as **`Q8_0` GGUF** for Ollama `0.34.1+`), paired with a sub-20 ms local **Citation-RAG** SQLite index over all **632 pages**.

**Source Books:**
- `Global_Innovation_Management_3e.pdf` — 293 pages (Preface + Chapters 1–14, English)
- `Gestion_Global_de_la_Innovacion_3e.pdf` — 339 pages (Prefacio + Capítulos 1–14, Latin American Spanish)

---

## Folder Map

| Folder / File | Purpose |
|---|---|
| `corpus/` | Lossless page-by-page (`pages_all.jsonl`) and semantic-chunk (`chunks_all.jsonl`) extraction of all 632 pages with exact book & PDF page provenance |
| `dataset/` | Curated, LLM-as-a-Judge filtered bilingual SFT datasets in OpenAI/Unsloth `messages` JSONL, ShareGPT JSONL, and Apple Silicon `mlx_lm` formats (`dataset_report.json`) |
| `rag/` | Standalone local SQLite FTS5 Citation-RAG DB (`gim_citation_rag.db`), CLI (`gim_rag_cli.py`), and OpenAI-compatible FastAPI proxy (`gim_rag_server.py`) |
| `training_bundle/unsloth_studio/` | Visual Unsloth Studio / Desktop guide, YAML Data Recipe blueprint, and seed/curated CSVs |
| `training_bundle/nvidia_unsloth/` | Turnkey Unsloth QLoRA/LoRA training + `Q8_0`/`Q4_K_M` GGUF export script (`train_gim_llm_unsloth.py`), Google Colab notebook (`train_gim_llm_colab.ipynb`), Linux & Windows NVIDIA setup scripts |
| `training_bundle/apple_silicon_mlx/` | Turnkey Mac Studio (M2/M3/M4 Ultra) `mlx_lm.lora` → `mlx_lm.fuse` → `Q8_0` GGUF → Ollama pipeline |
| `training_bundle/ollama/` | Ready-to-use `Modelfile.gim-llm.q8`, `Modelfile.gim-llm.q4`, Windows/Linux/macOS Ollama deploy + smoke-test scripts, and `llama-server --lora` script |
| `scripts/` | Reproducible 5-step pipeline (`01_extract_and_chunk.py` through `05_verify_bundle.py`) |

---

## Quick Start on Your Target GPU Machine

Copy the `innovation_LLMs/` folder (or just `dataset/` + `training_bundle/` + `rag/`) to your GPU workstation and pick your path:

### Path A: Unsloth Studio / Desktop (No-Code Web/Desktop UI)
See [`training_bundle/unsloth_studio/GIM_Data_Recipe_Guide.md`](training_bundle/unsloth_studio/GIM_Data_Recipe_Guide.md):
1. Install Unsloth Studio (`irm https://unsloth.ai/install.ps1 | iex` on Windows, or `curl -fsSL https://unsloth.ai/install.sh | sh` on Linux/macOS).
2. Open **Fine-Tune**, select **`unsloth/Qwen2.5-7B-Instruct-bnb-4bit`**, upload `dataset/gim_llm_train_messages.jsonl` & `dataset/gim_llm_val_messages.jsonl` (`r=32`, `alpha=64`, 3 epochs, train on responses only).
3. Export merged **`Q8_0` GGUF** and import into Ollama with `training_bundle/ollama/Modelfile.gim-llm.q8`.

### Path B: NVIDIA GPU CLI (RTX 5060 Ti / 4090 / `westland-ultra9` / `clawinc` Dual-Titan)
**Linux / WSL2 / RunPod:**
```bash
cd training_bundle/nvidia_unsloth
bash setup_nvidia_linux.sh
source .venv_unsloth/bin/activate

# On dual-GPU servers (e.g. clawinc), pin strictly to GPU 1 so live Ollama on GPU 0 is untouched:
# CUDA_VISIBLE_DEVICES=1 python train_gim_llm_unsloth.py ...
python train_gim_llm_unsloth.py \
    --train-file ../../dataset/gim_llm_train_messages.jsonl \
    --val-file ../../dataset/gim_llm_val_messages.jsonl \
    --output-dir ../../outputs/gim-llm-qwen2.5-7b \
    --epochs 3 --batch-size 2 --grad-accum 8 --export-q4
```

**Windows NVIDIA Workstation (PowerShell):**
```powershell
cd training_bundle\nvidia_unsloth
.\setup_nvidia_windows.ps1
.\.venv_unsloth\Scripts\python.exe .\train_gim_llm_unsloth.py `
    --train-file ..\..\dataset\gim_llm_train_messages.jsonl `
    --val-file ..\..\dataset\gim_llm_val_messages.jsonl `
    --output-dir ..\..\outputs\gim-llm-qwen2.5-7b `
    --epochs 3 --batch-size 2 --grad-accum 8 --export-q4
```

### Path C: Google Colab (T4 / L4 / A100)
Upload [`training_bundle/nvidia_unsloth/train_gim_llm_colab.ipynb`](training_bundle/nvidia_unsloth/train_gim_llm_colab.ipynb) to Colab, upload `gim_llm_train_messages.jsonl` and `gim_llm_val_messages.jsonl`, run all cells, and download the merged `Q8_0` GGUF + `Modelfile`.

### Path D: Apple Silicon Mac Studio (M2/M3/M4 Ultra)
```bash
cd training_bundle/apple_silicon_mlx
bash train_gim_llm_mlx.sh
```

---

## Deploying to Ollama (`0.34.1+`) & Pairing with Citation-RAG

**Deploy merged `Q8_0` GGUF to Ollama:**
```powershell
# Windows
.\training_bundle\ollama\create_ollama_model.ps1 -GgufPath ".\outputs\gim-llm-qwen2.5-7b\gguf\unsloth.Q8_0.gguf"

# Linux / macOS
bash training_bundle/ollama/create_ollama_model.sh ./outputs/gim-llm-qwen2.5-7b/gguf/unsloth.Q8_0.gguf
```

**Why `Q8_0` + Local Citation-RAG?**
- Merging the LoRA at **`Q8_0`** (~8.1 GB) preserves fine-tuned reasoning, Westland's crisp voice, and bilingual coaching style far better than aggressive 4-bit re-quantization.
- Pairing `gim-llm` with **`rag/gim_citation_rag.db`** eliminates factual drift on exact page numbers, tables, dates, and bibliographic references across all 632 pages:

```bash
# Instant local exact-page search (zero LLM needed):
python rag/gim_rag_cli.py --search "AI tokenomics gross margins burn multiple"
python rag/gim_rag_cli.py --search "empresa agéntica modelo circular Dorsey" --lang es

# Grounded Q&A with Ollama gim-llm + automatic book/PDF page citations:
python rag/gim_rag_cli.py --ask "Explain Mad Catz's 2015-2018 collapse with exact page citations."

# Drop-in OpenAI-compatible RAG server for Open WebUI, AnythingLLM, Tavus, or gim_companion:
uvicorn rag.gim_rag_server:app --host 127.0.0.1 --port 8095
```

---

## Dataset Metrics Summary
<!-- DATASET_STATS_START -->
- **Corpus Extracted:** 632 total pages (293 EN + 339 ES), 309,080 clean words, 451 LoRA chunks + 32 reference chunks (100% coverage of Preface + Chapters 1–14 in both editions).
- **Synthetic Generation (`Qwen/Qwen2.5-72B-Instruct`):** 2,383 raw conversations across all 477 chunk + cross-chapter + bilingual-bridge + honesty-calibration tasks.
- **After Programmatic Filter & LLM-as-a-Judge (`>= 4.0` fidelity & avg):** **1,984** curated conversations (**~886,675 tokens**; **1,871** train / **113** validation; **173** multi-turn coaching dialogues; **4.78 / 5.00** mean fidelity, **4.88 / 5.00** mean overall score).
- **Language Mix:** 887 English (44.7%), 1,049 Latin American Spanish (52.9%), 48 Bilingual EN↔ES Bridges (2.4%).
- **Task Mix:** 448 Conceptual, 447 Applied Coaching, 404 Case Analysis, 345 Quantitative Reasoning, 217 Workout Dialogues, 60 Cross-Chapter Synthesis, 48 Bilingual Bridges, 15 Epistemic/RAG Calibration.
<!-- DATASET_STATS_END -->
