# Using Unsloth Studio / Desktop with `consumer-llm` (INEGI + `pulse-mexico.com`)

This guide lets you attach the unified **9 official INEGI datasets + live `pulse-mexico.com` / `MexicoConsumerPulse` + Chapters 1–6 ideation & market-entry frameworks from *Global Innovation Management 3e* / *Gestión Global de la Innovación 3e*** to a local open-source LLM (`Qwen/Qwen2.5-7B-Instruct`) using **LoRA fine-tuning**, **Zero-Training Local Citation-RAG**, or **both together**.

---

## Option 1: LoRA Fine-Tuning in Unsloth Studio / Desktop (No-Code UI)

1. Install Unsloth Studio on your GPU workstation (`westland-ultra9`, campus RTX 5060 Ti / 4090, `clawinc` Dual-Titan, or Apple Silicon Mac Studio):
   - Windows: `irm https://unsloth.ai/install.ps1 | iex` (or `winget install --id UnslothAI.Unsloth -e`)
   - Linux / macOS: `curl -fsSL https://unsloth.ai/install.sh | sh`
2. Open **Unsloth Studio** → **Fine-Tune**:
   - **Base Model:** `unsloth/Qwen2.5-7B-Instruct-bnb-4bit` (or `Qwen/Qwen2.5-7B-Instruct` 16-bit on 24 GB+ VRAM)
   - **Train File:** `consumer_llm/dataset/consumer_llm_train_messages.jsonl`
   - **Validation File:** `consumer_llm/dataset/consumer_llm_val_messages.jsonl`
   - **Hyperparameters:** `r=32`, `alpha=64`, `rsLoRA=ON`, all linear modules (`q,k,v,o,gate,up,down`), **Train on Responses Only = ON**, `max_seq_length=4096`, `epochs=3`, `lr=1.5e-4`, effective batch `16`.
3. **Merge & Export to GGUF (`Q8_0` recommended):**
   - Export **`Q8_0`** (~8.1 GB) to preserve numerical and domain fidelity; optionally export **`Q4_K_M`** (~4.7 GB) for 16 GB laptops.
4. **Deploy into Ollama (`0.34.1+`):**
   ```bash
   ollama create consumer-llm -f training_bundle/ollama/Modelfile.consumer-llm.q8
   ollama run consumer-llm
   ```

---

## Option 2: Refresh or Extend Visually with Unsloth Studio Data Recipes

Whenever INEGI releases new monthly EMEC/IMCP/ENCO/INPC prints or `pulse-mexico.com` scrapes new Reddit/Mercado Libre complaints:
1. Re-run `inegi_unified_dataset/scripts/01_download_inegi_sources.py` → `02_build_unified_inegi_dataset.py` → `04_merge_pulse_mexico.py`.
2. Open **Unsloth Studio** → **Recipes** → upload `consumer_studio_seed_units.csv` (or `inegi_unified_dataset/exports/unsloth_studio_inegi_profiles.csv`).
3. Configure the visual recipe nodes per `consumer_unsloth_studio_recipe.yaml` (Generate → LLM-as-a-Judge `fidelity >= 4` → Export JSONL).

---

## Option 3: Instant Zero-Training Citation-RAG (Works Today on ANY Local Ollama Model!)

For exact peso figures, municipal firm counts, monthly CPI prints, verbatim Reddit/Mercado Libre complaints, or exact *Global Innovation Management 3e* Ch. 1–6 page citations—with **zero hallucination**—run our pre-built Citation-RAG database (`rag/consumer_citation_rag.db`, **3,543** provenance-cited documents covering all 10 market datasets + 292 GIM/GGI Ch. 0–6 pages):

```bash
# Instant local CLI search (zero LLM required):
python rag/consumer_rag_cli.py --search "suministro de agua tinacos ENIGH DENUE"

# Grounded Q&A using local Ollama (works with fine-tuned consumer-llm OR stock qwen2.5:7b):
python rag/consumer_rag_cli.py --ask "Compare water-supply consumer pains vs ENIGH 2024 spend and DENUE 2026 firms."

# Drop-in OpenAI-compatible RAG gateway (Open WebUI / AnythingLLM / Tavus / Anáhuac avatars):
uvicorn rag.consumer_rag_server:app --host 127.0.0.1 --port 8096
```
