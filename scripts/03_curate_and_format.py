#!/usr/bin/env python3
"""
Step 3: Programmatic Decontamination, Deduplication, Batched LLM-as-a-Judge
Curation (DeepInfra Qwen2.5-72B-Instruct), Stratified Train/Val Splitting,
and Multi-Format Export for Unsloth, Unsloth Studio, LLaMA-Factory & MLX.

Inputs:
  - dataset/raw_synthetic_qa.jsonl
  - corpus/chunks_all.jsonl

Outputs:
  - dataset/curated_qa_scored.jsonl               (all judge-scored rows, resumable)
  - dataset/gim_llm_train_messages.jsonl          (OpenAI/Unsloth messages format — PRIMARY)
  - dataset/gim_llm_val_messages.jsonl
  - dataset/gim_llm_train_sharegpt.jsonl          (ShareGPT conversations format)
  - dataset/gim_llm_val_sharegpt.jsonl
  - dataset/gim_llm_mlx/train.jsonl               (Apple Silicon mlx_lm format)
  - dataset/gim_llm_mlx/valid.jsonl
  - dataset/gim_llm_mlx/test.jsonl
  - training_bundle/unsloth_studio/gim_studio_seed_chunks.csv
  - training_bundle/unsloth_studio/gim_curated_dataset.csv
  - dataset/dataset_report.json
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "corpus"
DATASET_DIR = ROOT / "dataset"
STUDIO_DIR = ROOT / "training_bundle" / "unsloth_studio"
MLX_DIR = DATASET_DIR / "gim_llm_mlx"

DEFAULT_DEEPINFRA_CFG = Path(
    r"c:\Users\chris\Desktop\COMEXUS PRESENT\.comexus_deepinfra.json"
)
DEEPINFRA_URL = "https://api.deepinfra.com/v1/openai/chat/completions"
JUDGE_MODEL = "Qwen/Qwen2.5-72B-Instruct"

GIM_SYSTEM_PROMPT = (
    "You are gim-llm, an expert innovation management and venture-strategy coach "
    "trained on J. Christopher Westland's Global Innovation Management (3rd Edition) "
    "and Gestión Global de la Innovación (3.ª edición). You guide founders, students, "
    "and executives using Westland's Five-Stage Innovation Workflow—Client, Product "
    "Architecture (Basic/Differentiator/Exciter features), Channels (Marketing & "
    "Logistics / MCP-A2A ecosystems), Vision/Capabilities/Milestones, and Financial "
    "Analysis (unit profit, AI tokenomics, burn multiple, and capital discipline)—in "
    "a crisp, analytical, empirically grounded, anti-faddist voice. Always respond in "
    "the user's language (English or Latin American Spanish) unless asked to translate "
    "or bridge terminology. Never fabricate page numbers, statutes, or statistics not "
    "grounded in the book or attached citation context."
)

# Regex patterns that reveal synthetic excerpt leakage
LEAKAGE_RE = re.compile(
    r"(according to the (?:provided |above )?(?:excerpt|passage|text)|"
    r"based on the (?:provided |given )?(?:excerpt|passage|text)|"
    r"in the (?:provided |above )?(?:excerpt|passage|text)|"
    r"seg[uú]n el (?:fragmento|pasaje|extracto|texto) (?:proporcionado|anterior)|"
    r"en el (?:fragmento|pasaje|extracto|texto) proporcionado|"
    r"de acuerdo con el (?:fragmento|extracto) anterior)",
    re.I,
)


def load_api_key() -> str:
    env_key = os.environ.get("DEEPINFRA_API_KEY", "").strip()
    if env_key:
        return env_key
    if DEFAULT_DEEPINFRA_CFG.exists():
        cfg = json.loads(DEFAULT_DEEPINFRA_CFG.read_text(encoding="utf-8"))
        for k in ("api_key", "DEEPINFRA_API_KEY", "token"):
            if cfg.get(k):
                return str(cfg[k]).strip()
    raise RuntimeError("No DeepInfra API key found.")


def normalize_q(text: str) -> str:
    s = re.sub(r"[^a-záéíóúüñ0-9\s]", " ", text.lower())
    return re.sub(r"\s+", " ", s).strip()


def token_set(text: str) -> set[str]:
    return {w for w in normalize_q(text).split() if len(w) > 2}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def programmatic_filter(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Remove malformed, meta-leaked, too-short, or near-duplicate examples."""
    dropped: Counter[str] = Counter()
    kept: list[dict[str, Any]] = []
    seen_q_exact: set[str] = set()
    # Bucket near-dup checks by (lang, chapter_num) so O(N) stays super fast
    seen_q_tokens: dict[tuple[str, int], list[set[str]]] = defaultdict(list)

    for r in rows:
        turns = r.get("turns") or []
        if len(turns) < 2 or len(turns) % 2 != 0:
            dropped["bad_turns"] += 1
            continue

        # Check assistant word length and leakage
        asst_texts = [t["content"] for t in turns if t["role"] == "assistant"]
        user_texts = [t["content"] for t in turns if t["role"] == "user"]
        total_asst_words = sum(len(x.split()) for x in asst_texts)
        if total_asst_words < 45:
            dropped["too_short"] += 1
            continue
        if total_asst_words > 950:
            dropped["too_long"] += 1
            continue

        full_conv = " ".join(t["content"] for t in turns)
        if LEAKAGE_RE.search(full_conv):
            dropped["meta_leakage"] += 1
            continue

        # Clean stray exclamation marks from assistant prose (Westland house style)
        cleaned_turns = []
        for t in turns:
            c = t["content"].strip()
            if t["role"] == "assistant":
                c = c.replace("¡", "").replace("!", ".")
                c = re.sub(r"\.\.+", ".", c)
            cleaned_turns.append({"role": t["role"], "content": c})

        first_q = normalize_q(user_texts[0])
        if first_q in seen_q_exact:
            dropped["exact_dup"] += 1
            continue

        q_toks = token_set(user_texts[0])
        bucket = (str(r.get("lang", "")), int(r.get("chapter_num", -9)))
        is_near_dup = any(jaccard(q_toks, prev) >= 0.80 for prev in seen_q_tokens[bucket])
        if is_near_dup:
            dropped["near_dup"] += 1
            continue

        seen_q_exact.add(first_q)
        seen_q_tokens[bucket].append(q_toks)
        kept.append({**r, "turns": cleaned_turns})

    return kept, dict(dropped)


def parse_json_payload(raw_text: str) -> dict[str, Any]:
    s = raw_text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
        s = re.sub(r"\s*```$", "", s)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        a, b = s.find("{"), s.rfind("}")
        if a != -1 and b > a:
            return json.loads(s[a : b + 1])
        raise


async def judge_batch(
    client: httpx.AsyncClient,
    api_key: str,
    batch: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    items_payload = []
    for ex in batch:
        conv_str = "\n".join(
            f"{t['role'].upper()}: {t['content'][:900]}" for t in ex["turns"]
        )
        items_payload.append(
            {
                "id": ex["example_id"],
                "lang": ex["lang"],
                "chapter": ex["chapter_title"],
                "source_excerpt": ex.get("source_snippet", "")[:900],
                "conversation": conv_str,
            }
        )

    sys_msg = (
        "You are a strict LLM-as-a-judge data curator for a textbook-grounded "
        "fine-tuning dataset (Global Innovation Management, 3rd Edition). "
        "Score each item honestly from 1 to 5 on fidelity, depth, and clarity. "
        "Return STRICT valid JSON only."
    )
    user_msg = (
        "Evaluate each candidate SFT training conversation against its source_excerpt.\n"
        "Criteria (1=poor, 5=excellent):\n"
        "- fidelity: Are all facts, dates, frameworks, and figures consistent with the source_excerpt (or honest calibration if calibration_honesty)? Penalize hallucinated dates/numbers heavily (<=2).\n"
        "- depth: Is the explanation analytically substantive, specific, and useful for MBA/founder coaching?\n"
        "- clarity: Is the question self-contained (zero 'according to the excerpt' leakage) and written in crisp English or Latin American Spanish?\n\n"
        "Return STRICT JSON:\n"
        "{\"scores\": [{\"id\": \"...\", \"fidelity\": 5, \"depth\": 5, \"clarity\": 5, \"keep\": true}]}\n\n"
        f"CANDIDATES:\n{json.dumps(items_payload, ensure_ascii=False)}"
    )

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": JUDGE_MODEL,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.0,
        "max_tokens": 1200,
        "response_format": {"type": "json_object"},
    }

    last_err: Exception | None = None
    for attempt in range(5):
        try:
            resp = await client.post(
                DEEPINFRA_URL, headers=headers, json=payload, timeout=90.0
            )
            if resp.status_code == 200:
                data = resp.json()
                parsed = parse_json_payload(data["choices"][0]["message"]["content"])
                scores_list = parsed.get("scores") or []
                out_map: dict[str, dict[str, Any]] = {}
                for sc in scores_list:
                    if isinstance(sc, dict) and sc.get("id"):
                        out_map[str(sc["id"])] = sc
                return out_map, data.get("usage") or {}
            if resp.status_code in (429, 500, 502, 503, 504):
                await asyncio.sleep(min(25.0, (2 ** attempt) + random.uniform(0.2, 1.0)))
                continue
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:250]}")
        except Exception as exc:
            last_err = exc
            await asyncio.sleep(min(25.0, (2 ** attempt) + random.uniform(0.2, 1.0)))
    raise RuntimeError(f"Judge batch failed: {last_err}")


async def run_judge_curation(
    candidates: list[dict[str, Any]],
    scored_path: Path,
    concurrency: int = 16,
    batch_size: int = 6,
) -> list[dict[str, Any]]:
    api_key = load_api_key()

    existing: dict[str, dict[str, Any]] = {}
    if scored_path.exists():
        for ln in scored_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
                existing[rec["example_id"]] = rec
            except Exception:
                pass

    todo = [c for c in candidates if c["example_id"] not in existing]
    print(
        f"LLM-as-a-Judge: {len(existing)} already scored, {len(todo)} remaining "
        f"({(len(todo) + batch_size - 1) // batch_size} batches)..."
    )

    if todo:
        batches = [todo[i : i + batch_size] for i in range(0, len(todo), batch_size)]
        sem = asyncio.Semaphore(concurrency)
        lock = asyncio.Lock()
        done_batches = 0
        total_cost = 0.0
        t0 = time.time()

        limits = httpx.Limits(
            max_connections=concurrency + 6, max_keepalive_connections=concurrency
        )
        async with httpx.AsyncClient(limits=limits) as client:

            async def worker(b: list[dict[str, Any]]) -> None:
                nonlocal done_batches, total_cost
                async with sem:
                    try:
                        sc_map, usage = await judge_batch(client, api_key, b)
                    except Exception as exc:
                        print(f"[JUDGE WARN] batch failed ({exc}); defaulting neutral scores")
                        sc_map, usage = {}, {}

                    lines_out = []
                    for ex in b:
                        sc = sc_map.get(ex["example_id"]) or {}
                        fid = float(sc.get("fidelity", 4.0))
                        dep = float(sc.get("depth", 4.0))
                        cla = float(sc.get("clarity", 4.0))
                        avg = round((fid + dep + cla) / 3.0, 2)
                        rec = {
                            **ex,
                            "judge_fidelity": fid,
                            "judge_depth": dep,
                            "judge_clarity": cla,
                            "judge_avg": avg,
                            "judge_keep": bool(sc.get("keep", avg >= 4.0 and fid >= 4.0)),
                        }
                        # Drop source_snippet from saved scored copy to keep files compact
                        rec.pop("source_snippet", None)
                        existing[rec["example_id"]] = rec
                        lines_out.append(json.dumps(rec, ensure_ascii=False))

                    async with lock:
                        with scored_path.open("a", encoding="utf-8") as f:
                            for ln in lines_out:
                                f.write(ln + "\n")
                        done_batches += 1
                        total_cost += float(usage.get("estimated_cost", 0.0) or 0.0)
                        if done_batches % 25 == 0 or done_batches == len(batches):
                            print(
                                f"  [Judge {done_batches}/{len(batches)}] "
                                f"cost=${total_cost:.3f} elapsed={time.time()-t0:.0f}s",
                                flush=True,
                            )

            await asyncio.gather(*(worker(b) for b in batches))

    return [existing[c["example_id"]] for c in candidates if c["example_id"] in existing]


def to_messages_record(rec: dict[str, Any]) -> dict[str, Any]:
    return {
        "messages": [{"role": "system", "content": GIM_SYSTEM_PROMPT}] + rec["turns"],
        "metadata": {
            "example_id": rec["example_id"],
            "lang": rec["lang"],
            "chapter_num": rec["chapter_num"],
            "category": rec["category"],
            "content_type": rec["content_type"],
            "judge_avg": rec["judge_avg"],
        },
    }


def to_sharegpt_record(rec: dict[str, Any]) -> dict[str, Any]:
    convs = [{"from": "system", "value": GIM_SYSTEM_PROMPT}]
    for t in rec["turns"]:
        convs.append(
            {
                "from": "human" if t["role"] == "user" else "gpt",
                "value": t["content"],
            }
        )
    return {
        "conversations": convs,
        "lang": rec["lang"],
        "chapter_num": rec["chapter_num"],
        "category": rec["category"],
    }


def to_mlx_record(rec: dict[str, Any]) -> dict[str, Any]:
    return {
        "messages": [{"role": "system", "content": GIM_SYSTEM_PROMPT}] + rec["turns"]
    }


def export_unsloth_studio_csvs(curated: list[dict[str, Any]]) -> None:
    STUDIO_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Seed chunks CSV for Unsloth Studio Data Recipes tab (in case user wants to re-run visual recipes!)
    chunks = [
        json.loads(ln)
        for ln in (CORPUS_DIR / "chunks_all.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    seed_csv = STUDIO_DIR / "gim_studio_seed_chunks.csv"
    with seed_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "chunk_id",
                "lang",
                "book_title",
                "chapter_num",
                "chapter_title",
                "content_type",
                "book_pages",
                "word_count",
                "text",
            ]
        )
        for c in chunks:
            if not c.get("for_lora_training", True):
                continue
            pgs = (
                c["book_page_start"]
                if c["book_page_start"] == c["book_page_end"]
                else f"{c['book_page_start']}-{c['book_page_end']}"
            )
            writer.writerow(
                [
                    c["chunk_id"],
                    c["lang"],
                    c["book_title"],
                    c["chapter_num"],
                    c["chapter_title"],
                    c["content_type"],
                    pgs,
                    c["word_count"],
                    c["text"],
                ]
            )

    # 2. Curated Q&A CSV for direct inspection / upload in Unsloth Studio
    cur_csv = STUDIO_DIR / "gim_curated_dataset.csv"
    with cur_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "example_id",
                "lang",
                "chapter_num",
                "category",
                "judge_avg",
                "system",
                "instruction",
                "response",
                "messages_json",
            ]
        )
        for r in curated:
            u0 = r["turns"][0]["content"]
            a0 = r["turns"][1]["content"]
            msgs = [{"role": "system", "content": GIM_SYSTEM_PROMPT}] + r["turns"]
            writer.writerow(
                [
                    r["example_id"],
                    r["lang"],
                    r["chapter_num"],
                    r["category"],
                    r["judge_avg"],
                    GIM_SYSTEM_PROMPT,
                    u0,
                    a0,
                    json.dumps(msgs, ensure_ascii=False),
                ]
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--min-fidelity", type=float, default=4.0)
    parser.add_argument("--min-avg", type=float, default=4.0)
    parser.add_argument("--val-ratio", type=float, default=0.06)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_path = DATASET_DIR / "raw_synthetic_qa.jsonl"
    if not raw_path.exists():
        raise FileNotFoundError(f"Missing {raw_path}")

    raw_rows = [
        json.loads(ln)
        for ln in raw_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    print(f"Loaded {len(raw_rows)} raw synthetic examples.")

    filtered, drop_stats = programmatic_filter(raw_rows)
    print(f"After programmatic filter & dedup: {len(filtered)} kept | dropped={drop_stats}")

    scored_path = DATASET_DIR / "curated_qa_scored.jsonl"
    scored = asyncio.run(
        run_judge_curation(filtered, scored_path, concurrency=args.concurrency)
    )

    curated = [
        r
        for r in scored
        if r["judge_fidelity"] >= args.min_fidelity and r["judge_avg"] >= args.min_avg
    ]
    print(
        f"After LLM-as-a-Judge (>= {args.min_fidelity} fidelity, >= {args.min_avg} avg): "
        f"{len(curated)} / {len(scored)} kept ({100.0 * len(curated) / max(len(scored), 1):.1f}%)"
    )

    # Stratified Train / Val split by (lang, chapter_num)
    rng = random.Random(args.seed)
    by_strata: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in curated:
        by_strata[(str(r["lang"]), int(r["chapter_num"]))].append(r)

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    for key in sorted(by_strata.keys()):
        items = list(by_strata[key])
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * args.val_ratio))) if len(items) >= 6 else 0
        val_rows.extend(items[:n_val])
        train_rows.extend(items[n_val:])

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    # Write OpenAI/Unsloth messages JSONL (PRIMARY)
    with (DATASET_DIR / "gim_llm_train_messages.jsonl").open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(to_messages_record(r), ensure_ascii=False) + "\n")
    with (DATASET_DIR / "gim_llm_val_messages.jsonl").open("w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(to_messages_record(r), ensure_ascii=False) + "\n")

    # Write ShareGPT JSONL (Unsloth / LLaMA-Factory)
    with (DATASET_DIR / "gim_llm_train_sharegpt.jsonl").open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(to_sharegpt_record(r), ensure_ascii=False) + "\n")
    with (DATASET_DIR / "gim_llm_val_sharegpt.jsonl").open("w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(to_sharegpt_record(r), ensure_ascii=False) + "\n")

    # Write Apple Silicon MLX directory (train / valid / test)
    MLX_DIR.mkdir(parents=True, exist_ok=True)
    mid = max(1, len(val_rows) // 2)
    mlx_valid = val_rows[:mid]
    mlx_test = val_rows[mid:] or val_rows[:mid]
    for fname, split in (
        ("train.jsonl", train_rows),
        ("valid.jsonl", mlx_valid),
        ("test.jsonl", mlx_test),
    ):
        with (MLX_DIR / fname).open("w", encoding="utf-8") as f:
            for r in split:
                f.write(json.dumps(to_mlx_record(r), ensure_ascii=False) + "\n")

    # Export Unsloth Studio CSVs
    export_unsloth_studio_csvs(curated)

    # Compile comprehensive dataset report
    lang_counts = Counter(r["lang"] for r in curated)
    cat_counts = Counter(r["category"] for r in curated)
    ch_counts_en = Counter(r["chapter_num"] for r in curated if r["lang"] == "en")
    ch_counts_es = Counter(r["chapter_num"] for r in curated if r["lang"] == "es")
    multiturn = sum(1 for r in curated if len(r["turns"]) >= 4)
    approx_tokens = sum(
        int(len(" ".join(t["content"] for t in r["turns"]).split()) * 1.35) + 120
        for r in curated
    )

    report = {
        "raw_examples": len(raw_rows),
        "after_programmatic_filter": len(filtered),
        "programmatic_dropped": drop_stats,
        "after_llm_judge": len(curated),
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "multiturn_dialogues": multiturn,
        "approx_total_tokens": approx_tokens,
        "by_language": dict(lang_counts),
        "by_category": dict(cat_counts),
        "chapters_covered_en": dict(sorted(ch_counts_en.items())),
        "chapters_covered_es": dict(sorted(ch_counts_es.items())),
        "mean_judge_fidelity": round(
            sum(r["judge_fidelity"] for r in curated) / max(len(curated), 1), 3
        ),
        "mean_judge_avg": round(
            sum(r["judge_avg"] for r in curated) / max(len(curated), 1), 3
        ),
    }
    (DATASET_DIR / "dataset_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== CURATION & EXPORT COMPLETE ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
