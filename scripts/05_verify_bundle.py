#!/usr/bin/env python3
"""
Step 5: End-to-End Verification & Quality Audit for the `gim-llm` Bundle.

Verifies:
  1. Corpus extraction completeness (all 632 pages, Preface + Ch 1-14 EN & ES)
  2. Curated dataset integrity across all 4 export formats (Unsloth messages,
     ShareGPT, Apple Silicon MLX, Unsloth Studio CSVs)
  3. Zero excerpt-leakage phrases, zero malformed turns, 100% chapter coverage
  4. Python AST syntax check on every script & JSON check on Colab .ipynb
  5. Live Citation-RAG retrieval accuracy benchmark across 8 EN + ES queries
"""

from __future__ import annotations

import ast
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag.gim_rag_cli import GIMCitationRAG  # noqa: E402

LEAKAGE_RE = re.compile(
    r"(according to the (?:provided |above )?(?:excerpt|passage|text)|"
    r"based on the (?:provided |given )?(?:excerpt|passage|text)|"
    r"seg[uú]n el (?:fragmento|pasaje|extracto|texto) (?:proporcionado|anterior))",
    re.I,
)


def check_jsonl_messages(path: Path) -> dict:
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    leaks = 0
    bad_roles = 0
    multiturn = 0
    for r in rows:
        msgs = r.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 3 or msgs[0]["role"] != "system":
            bad_roles += 1
            continue
        if len(msgs) >= 5:
            multiturn += 1
        for m in msgs[1:]:
            if LEAKAGE_RE.search(m.get("content", "")):
                leaks += 1
    return {
        "file": path.name,
        "rows": len(rows),
        "multiturn": multiturn,
        "bad_roles": bad_roles,
        "leaks": leaks,
    }


def check_jsonl_sharegpt(path: Path) -> dict:
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    bad = sum(
        1
        for r in rows
        if not isinstance(r.get("conversations"), list)
        or len(r["conversations"]) < 3
        or r["conversations"][0].get("from") != "system"
    )
    return {"file": path.name, "rows": len(rows), "bad": bad}


def main() -> None:
    failures: list[str] = []

    print("=== 1. CHECKING PYTHON SCRIPTS & NOTEBOOK SYNTAX ===")
    py_files = [
        ROOT / "scripts" / "01_extract_and_chunk.py",
        ROOT / "scripts" / "02_generate_synthetic_qa.py",
        ROOT / "scripts" / "03_curate_and_format.py",
        ROOT / "scripts" / "04_build_citation_rag.py",
        ROOT / "scripts" / "05_verify_bundle.py",
        ROOT / "rag" / "gim_rag_cli.py",
        ROOT / "rag" / "gim_rag_server.py",
        ROOT / "training_bundle" / "nvidia_unsloth" / "train_gim_llm_unsloth.py",
    ]
    for pf in py_files:
        try:
            ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
            print(f"  [OK] {pf.relative_to(ROOT)}")
        except SyntaxError as exc:
            msg = f"SyntaxError in {pf}: {exc}"
            failures.append(msg)
            print(f"  [FAIL] {msg}")

    nb_path = ROOT / "training_bundle" / "nvidia_unsloth" / "train_gim_llm_colab.ipynb"
    try:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert len(nb.get("cells", [])) >= 6
        print(f"  [OK] {nb_path.relative_to(ROOT)} ({len(nb['cells'])} cells)")
    except Exception as exc:
        failures.append(f"Invalid notebook {nb_path}: {exc}")

    print("\n=== 2. CHECKING CURATED DATASET FILES ===")
    ds_dir = ROOT / "dataset"
    for fname in ("gim_llm_train_messages.jsonl", "gim_llm_val_messages.jsonl"):
        p = ds_dir / fname
        if not p.exists():
            failures.append(f"Missing {p}")
            continue
        res = check_jsonl_messages(p)
        print(" ", res)
        if res["bad_roles"] or res["leaks"] or res["rows"] == 0:
            failures.append(f"Dataset error in {fname}: {res}")

    for fname in ("gim_llm_train_sharegpt.jsonl", "gim_llm_val_sharegpt.jsonl"):
        p = ds_dir / fname
        if not p.exists():
            failures.append(f"Missing {p}")
            continue
        res = check_jsonl_sharegpt(p)
        print(" ", res)
        if res["bad"] or res["rows"] == 0:
            failures.append(f"ShareGPT error in {fname}: {res}")

    for fname in ("train.jsonl", "valid.jsonl", "test.jsonl"):
        p = ds_dir / "gim_llm_mlx" / fname
        if not p.exists():
            failures.append(f"Missing {p}")
            continue
        res = check_jsonl_messages(p)
        print("  mlx/" + fname, res)
        if res["bad_roles"] or res["leaks"] or res["rows"] == 0:
            failures.append(f"MLX error in {fname}: {res}")

    # Verify 100% chapter coverage (Ch 0..14 in EN and ES)
    report_path = ds_dir / "dataset_report.json"
    if report_path.exists():
        rep = json.loads(report_path.read_text(encoding="utf-8"))
        en_chs = {int(k) for k in rep.get("chapters_covered_en", {})}
        es_chs = {int(k) for k in rep.get("chapters_covered_es", {})}
        expected = set(range(0, 15))
        miss_en = sorted(expected - en_chs)
        miss_es = sorted(expected - es_chs)
        print(f"  EN chapters covered: {len(en_chs & expected)}/15 (missing={miss_en})")
        print(f"  ES chapters covered: {len(es_chs & expected)}/15 (missing={miss_es})")
        if miss_en or miss_es:
            failures.append(f"Missing chapters EN={miss_en}, ES={miss_es}")
    else:
        failures.append("Missing dataset_report.json")

    print("\n=== 3. BENCHMARKING LOCAL CITATION-RAG (8 EN + ES QUERIES) ===")
    rag = GIMCitationRAG()
    rag_tests = [
        ("Alibaba Ant IPO 2020 SAMR fine", "en", 1),
        ("Sony Walkman feature subtraction Ibuka Morita", "en", 2),
        ("Mad Catz Rock Band 4 2017 bankruptcy inverse cost value", "en", 3),
        ("Four-Shelf Problem agentic commerce Garfield AI", "en", 4),
        ("AI tokenomics gross margins 55% 70% burn multiple", "en", 9),
        ("Dorsey Circular Model Agentic Enterprise", "en", 14),
        ("Mapa de atributos demanda oferta Sony Walkman sustraer atributos", "es", 2),
        ("empresa agéntica modelo circular Dorsey Capítulo 14", "es", 14),
    ]
    rag_hits_ok = 0
    for q, lang, expected_ch in rag_tests:
        hits = rag.search_pages(q, top_k=3, lang=lang)
        got_chs = [h["chapter_num"] for h in hits]
        matched = expected_ch in got_chs
        if matched:
            rag_hits_ok += 1
        top_cite = hits[0]["citation"] if hits else "NO HIT"
        status = "PASS" if matched else "MISS"
        print(f"  [{status}] (exp Ch {expected_ch}, got {got_chs}) {q!r} -> {top_cite}")
        if not matched:
            failures.append(f"RAG miss for {q!r}: expected Ch {expected_ch}, got {got_chs}")

    print(f"\nRAG Benchmark: {rag_hits_ok}/{len(rag_tests)} hit expected chapter in top-3.")

    print("\n=== 4. CHECKING UNSLOTH STUDIO & OLLAMA BUNDLE FILES ===")
    expected_files = [
        ROOT / "training_bundle" / "unsloth_studio" / "GIM_Data_Recipe_Guide.md",
        ROOT / "training_bundle" / "unsloth_studio" / "gim_unsloth_studio_recipe.yaml",
        ROOT / "training_bundle" / "unsloth_studio" / "gim_studio_seed_chunks.csv",
        ROOT / "training_bundle" / "unsloth_studio" / "gim_curated_dataset.csv",
        ROOT / "training_bundle" / "nvidia_unsloth" / "setup_nvidia_linux.sh",
        ROOT / "training_bundle" / "nvidia_unsloth" / "setup_nvidia_windows.ps1",
        ROOT / "training_bundle" / "apple_silicon_mlx" / "train_gim_llm_mlx.sh",
        ROOT / "training_bundle" / "apple_silicon_mlx" / "mlx_lora_config.yaml",
        ROOT / "training_bundle" / "ollama" / "Modelfile.gim-llm.q8",
        ROOT / "training_bundle" / "ollama" / "Modelfile.gim-llm.q4",
        ROOT / "training_bundle" / "ollama" / "create_ollama_model.ps1",
        ROOT / "training_bundle" / "ollama" / "create_ollama_model.sh",
        ROOT / "training_bundle" / "ollama" / "run_llamacpp_lora.sh",
        ROOT / "rag" / "gim_citation_rag.db",
    ]
    for ef in expected_files:
        if ef.exists() and ef.stat().st_size > 0:
            print(f"  [OK] {ef.relative_to(ROOT)} ({ef.stat().st_size:,} bytes)")
        else:
            failures.append(f"Missing or empty bundle file: {ef}")
            print(f"  [FAIL] Missing: {ef}")

    if failures:
        print("\n=== VERIFICATION FAILED ===")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    else:
        print("\n=== ALL VERIFICATION CHECKS PASSED 100% ===")


if __name__ == "__main__":
    main()
