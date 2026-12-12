# Using Unsloth Studio / Desktop with the `gim-llm` Dataset Bundle

This guide covers both ways to use **Unsloth Studio / Desktop** on your GPU workstation (`westland-ultra9`, campus RTX 5060 Ti / RTX 4090, `clawinc` Dual-Titan, or Apple Silicon Mac Studio):

1. **Fast Path (Recommended right now):** Import the already-generated, LLM-as-a-Judge curated dataset (`dataset/gim_llm_train_messages.jsonl`) directly into Unsloth Studio's **Fine-Tune** tab—zero waiting for synthetic data generation.
2. **Visual Data Recipes Path (For adding future books, chapters, or INEGI government data):** Upload `gim_studio_seed_chunks.csv` (or any new PDFs/CSVs) into Unsloth Studio's **Recipes** tab to visually build, preview, and expand synthetic datasets.

---

## 1. Install Unsloth Studio / Desktop on Your GPU Machine

**Windows (PowerShell — NVIDIA CUDA GPU recommended, Python 3.11–3.12):**
```powershell
irm https://unsloth.ai/install.ps1 | iex
# Or via winget:
winget install --id UnslothAI.Unsloth -e
```

**Linux / macOS:**
```bash
curl -fsSL https://unsloth.ai/install.sh | sh
```

Launch Unsloth Studio from your desktop icon or terminal (`unsloth studio`).

---

## 2. Fast Path: Fine-Tune `gim-llm` in Unsloth Studio (No-Code UI)

1. Open **Unsloth Studio** → **Fine-Tune** tab.
2. **Base Model:** Select **`unsloth/Qwen2.5-7B-Instruct-bnb-4bit`** (or `Qwen/Qwen2.5-7B-Instruct` 16-bit if you have 24 GB+ VRAM).
3. **Dataset:** Click **Upload Local Dataset** and select:
   - Training file: `dataset/gim_llm_train_messages.jsonl` (OpenAI `messages` format; or `dataset/gim_llm_train_sharegpt.jsonl` if selecting ShareGPT).
   - Validation file: `dataset/gim_llm_val_messages.jsonl`.
4. **Recommended Hyperparameters** (calibrated for ~2,000+ curated bilingual textbook examples):
   - **LoRA Rank (`r`):** `32`
   - **LoRA Alpha:** `64` (enable **rsLoRA** if shown)
   - **Target Modules:** All linear layers (`q, k, v, o, gate, up, down`)
   - **Train on Responses Only:** **ON** (Qwen 2.5 ChatML)
   - **Max Sequence Length:** `4096`
   - **Epochs:** `3`
   - **Learning Rate:** `1.5e-4` (cosine schedule, 6% warmup)
   - **Batch Size / Grad Accumulation:** `2` × `8` (effective batch = `16`)
5. Click **Start Training** and monitor validation loss until completion (~20–40 min on RTX 4090 / 5060 Ti / Titan RTX).
6. **Merge & Export to GGUF:**
   - Open the finished run → **Export** → **GGUF**.
   - Select **`Q8_0`** (~8.1 GB) as your primary export (small LoRA fine-tunes retain noticeably higher accuracy at `Q8_0` than `Q4_K_M`).
   - Optionally also export **`Q4_K_M`** (~4.7 GB) for 16 GB laptops.
7. **Deploy to Ollama (`0.34.1+`):**
   - Copy the exported `.gguf` next to `training_bundle/ollama/Modelfile.gim-llm.q8` and run:
     ```bash
     ollama create gim-llm -f Modelfile.gim-llm.q8
     ollama run gim-llm
     ```

---

## 3. Visual Data Recipes Path (Adding Future Books or INEGI Government Data)

When you later want to fold in new chapters, Anáhuac student cases, or Mexican INEGI datasets (`ENIGH`, `DENUE`, `EMEC`, `DataMéxico`):

1. Open **Unsloth Studio** → **Recipes** tab → **New Recipe**.
2. Upload `training_bundle/unsloth_studio/gim_studio_seed_chunks.csv` (or drop new PDFs/CSVs directly).
3. Configure the teacher LLM endpoint:
   - **Cloud fast teacher:** `https://api.deepinfra.com/v1/openai` with `Qwen/Qwen2.5-72B-Instruct`, OR
   - **Private local teacher:** `http://100.77.93.2:11434/v1` (`clawinc`) with `qwen3:32b` or `qwen2.5:14b`.
4. Add the 3 visual graph nodes matching `gim_unsloth_studio_recipe.yaml`:
   - **Node 1 (Generate):** Produce self-contained Q&A, quantitative reasoning, and Shark Tank 5-stage coaching dialogues (explicitly forbidding *"according to the excerpt"* phrasing).
   - **Node 2 (LLM-as-a-Judge):** Score `fidelity`, `depth`, and `clarity` (1–5) and filter `fidelity >= 4` & `avg >= 4.0`.
   - **Node 3 (Export):** Save as OpenAI `messages` JSONL and merge with `dataset/gim_llm_train_messages.jsonl`.

---

## 4. Pair `gim-llm` with Exact-Page Citation-RAG

Even an excellent Q8_0 LoRA compresses textbook prose probabilistically rather than verbatim. Whenever you or your students need **exact page numbers, tables, equations, or bibliographic citations**, run our pre-built local SQLite Citation-RAG layer (`rag/gim_citation_rag.db` covering all 632 pages):

```bash
# Instant CLI query with exact [GIM 3e, Ch. N, Book p. X / PDF p. Y] citations:
python rag/gim_rag_cli.py --ask "What are the exact AI tokenomics gross margins vs legacy SaaS?"

# Or start the OpenAI-compatible RAG proxy for Open WebUI / AnythingLLM / gim_companion:
uvicorn rag.gim_rag_server:app --host 127.0.0.1 --port 8095
```
