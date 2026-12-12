#!/usr/bin/env python3
"""
Step 5: End-to-End Verification & Quality Audit for the `consumer-llm` Bundle
(9 official INEGI datasets + live pulse-mexico.com / MexicoConsumerPulse
 + Global Innovation Management / Gestión Global de la Innovación 3e Preface & Chapters 1-6).

Verifies:
  1. Python AST syntax check across all scripts + Colab .ipynb JSON validity
  2. Curated dataset integrity across all 4 formats (Unsloth messages, ShareGPT,
     Apple Silicon MLX, Unsloth Studio CSVs) — zero meta-leakage, zero bad roles
  3. Coverage across INEGI + pulse-mexico units, GIM/GGI 3e Preface & Ch. 1-6,
     and fused GIM Ch. 1-6 x INEGI/pulse-mexico ideation bridges
  4. Strict GIM scope check: Preface + Chapters 1-6 included; ZERO Chapters 7-14
  5. Live 10-query bilingual Citation-RAG benchmark across INEGI, pulse-mexico,
     and GIM/GGI 3e Chapters 1-6 ideation frameworks
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag.consumer_rag_cli import ConsumerCitationRAG  # noqa: E402

LEAKAGE_RE = re.compile(
    r"(according to the (?:provided |above )?(?:excerpt|passage|text|dossier)|"
    r"seg[uú]n (?:el fragmento|la ficha|el extracto|el texto) (?:proporcionado|anterior))",
    re.I,
)


def check_messages(path: Path) -> dict:
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    bad = 0
    leaks = 0
    mt = 0
    for r in rows:
        msgs = r.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 3 or msgs[0]["role"] != "system":
            bad += 1
            continue
        if len(msgs) >= 5:
            mt += 1
        for m in msgs[1:]:
            if LEAKAGE_RE.search(m.get("content", "")):
                leaks += 1
    return {"file": path.name, "rows": len(rows), "multiturn": mt, "bad": bad, "leaks": leaks}


def main() -> None:
    failures: list[str] = []

    print("=== 1. CHECKING PYTHON SCRIPTS & NOTEBOOK SYNTAX ===")
    for pf in [
        ROOT / "scripts" / "01_build_consumer_corpus.py",
        ROOT / "scripts" / "02_generate_consumer_qa.py",
        ROOT / "scripts" / "03_curate_and_format_consumer.py",
        ROOT / "scripts" / "04_build_consumer_rag.py",
        ROOT / "scripts" / "05_verify_consumer_bundle.py",
        ROOT / "rag" / "consumer_rag_cli.py",
        ROOT / "rag" / "consumer_rag_server.py",
        ROOT / "training_bundle" / "nvidia_unsloth" / "train_consumer_llm_unsloth.py",
    ]:
        try:
            ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
            print(f"  [OK] {pf.relative_to(ROOT)}")
        except SyntaxError as exc:
            failures.append(f"SyntaxError in {pf}: {exc}")

    nb_p = ROOT / "training_bundle" / "nvidia_unsloth" / "train_consumer_llm_colab.ipynb"
    nb = json.loads(nb_p.read_text(encoding="utf-8"))
    assert len(nb.get("cells", [])) >= 6
    print(f"  [OK] {nb_p.relative_to(ROOT)} ({len(nb['cells'])} cells)")

    print("\n=== 2. CHECKING CURATED DATASET FILES ===")
    ds = ROOT / "dataset"
    for fn in ("consumer_llm_train_messages.jsonl", "consumer_llm_val_messages.jsonl"):
        p = ds / fn
        res = check_messages(p)
        print(" ", res)
        if res["bad"] or res["leaks"] or res["rows"] == 0:
            failures.append(f"Messages error in {fn}: {res}")

    for fn in ("consumer_llm_train_sharegpt.jsonl", "consumer_llm_val_sharegpt.jsonl"):
        rows = [json.loads(ln) for ln in (ds / fn).read_text(encoding="utf-8").splitlines() if ln.strip()]
        bad = sum(1 for r in rows if not isinstance(r.get("conversations"), list) or r["conversations"][0].get("from") != "system")
        print(f"  {fn}: rows={len(rows)}, bad={bad}")
        if bad or not rows:
            failures.append(f"ShareGPT error in {fn}")

    for fn in ("train.jsonl", "valid.jsonl", "test.jsonl"):
        res = check_messages(ds / "consumer_llm_mlx" / fn)
        print("  mlx/" + fn, res)
        if res["bad"] or res["leaks"] or res["rows"] == 0:
            failures.append(f"MLX error in {fn}: {res}")

    rep = json.loads((ds / "dataset_report.json").read_text(encoding="utf-8"))
    print("  Report summary:", json.dumps({
        "curated_total": rep["after_llm_judge"],
        "inegi_pulse": rep.get("curated_inegi_pulse_examples", 0),
        "gim_ch0_6": rep.get("curated_gim_ch0_6_examples", 0),
        "gim_x_inegi_bridges": rep.get("fused_gim_x_inegi_bridges", 0),
        "train": rep["train_examples"],
        "val": rep["val_examples"],
        "by_lang": rep["by_language"],
        "with_pulse": rep["examples_with_pulse_voice"],
        "mean_fidelity": rep["mean_judge_fidelity"],
        "mean_avg": rep["mean_judge_avg"],
    }))
    if rep.get("curated_gim_ch0_6_examples", 0) < 500:
        failures.append(f"GIM Ch 0-6 examples unexpectedly low: {rep.get('curated_gim_ch0_6_examples')}")
    if rep.get("fused_gim_x_inegi_bridges", 0) < 20:
        failures.append(f"Fused GIMxINEGI bridges unexpectedly low: {rep.get('fused_gim_x_inegi_bridges')}")

    # Strict scope check: ZERO GIM Chapters 7-14 in dataset or RAG DB
    bad_ch_units = [u for u in rep.get("by_unit_type", {}) if re.search(r"gim_ideation_ch(0[7-9]|1[0-4])", u)]
    if bad_ch_units:
        failures.append(f"Out-of-scope GIM Ch. 7-14 units found in dataset: {bad_ch_units}")
    import sqlite3
    rag_conn = sqlite3.connect(str(ROOT / "rag" / "consumer_citation_rag.db"))
    rag_bad = rag_conn.execute(
        "SELECT COUNT(*) FROM documents WHERE doc_id GLOB '*_ch0[7-9]_*' OR doc_id GLOB '*_ch1[0-4]_*' "
        "OR scian_code GLOB 'GIM_CH0[7-9]' OR scian_code GLOB 'GIM_CH1[0-4]'"
    ).fetchone()[0]
    rag_gim = rag_conn.execute("SELECT COUNT(*) FROM documents WHERE doc_type = 'gim_ideation_ch1_6'").fetchone()[0]
    rag_total = rag_conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    rag_conn.close()
    print(f"  RAG Scope Audit: total={rag_total}, gim_ch0_6_pages={rag_gim}, gim_ch7_14_leaks={rag_bad}")
    if rag_bad > 0 or rag_gim < 200:
        failures.append(f"RAG scope mismatch: gim_ch0_6_pages={rag_gim}, gim_ch7_14_leaks={rag_bad}")

    print("\n=== 3. BENCHMARKING CONSUMER CITATION-RAG (10 EN + ES MARKET & IDEATION QUERIES) ===")
    rag = ConsumerCitationRAG()
    tests = [
        ("suministro de agua 0441 tinacos dolores consumidores", ("0441", "2213")),
        ("electricidad residencial CFE apagones 0451", ("0451", "2211")),
        ("ENDUTIH 2025 ecommerce online buyers barriers 37.3", ("ENDUTIH_2025", "4691")),
        ("comercio al por menor abarrotes 4611 DENUE CE 2024", ("4611",)),
        ("tiendas de autoservicio 4621 EMEC ingresos", ("4621",)),
        ("Yucatan Merida ENIGH DENUE ENDUTIH 31", ("31", "Yucatán")),
        ("Merida peer city arbitrage Queretaro San Pedro Zapopan", ("PULSE_ARBITRAGE", "31")),
        ("IMCP private consumption durable non durable 2026", ("IMCP", "UNIT_theme_imcp_macro")),
        ("Sony Walkman feature subtraction Demand-Side 3x3 Feature Map", ("GIM_CH02", "CH02")),
        ("Mapa de atributos Mad Catz caja morfológica estrategias de entrada", ("GIM_CH03", "CH03", "GIM_CH02", "CH02", "GIM_CH06")),
    ]
    ok_hits = 0
    for q, needles in tests:
        hits = rag.search(q, top_k=3)
        blob = " ".join(f"{h['doc_id']} {h['citation']} {h['ccif_code']} {h['scian_code']} {h['state_code']} {h['state_name']} {h['title']}" for h in hits)
        passed = any(n.lower() in blob.lower() for n in needles)
        if passed:
            ok_hits += 1
        else:
            failures.append(f"RAG miss for {q!r}: expected one of {needles}, got {[h['doc_id'] for h in hits]}")
        top = hits[0]["citation"] if hits else "NO HIT"
        print(f"  [{'PASS' if passed else 'MISS'}] {q!r} -> {top}")
    print(f"  RAG Benchmark: {ok_hits}/{len(tests)}")

    print("\n=== 4. CHECKING TRAINING BUNDLE & OLLAMA FILES ===")
    for ef in [
        ROOT / "training_bundle" / "unsloth_studio" / "Consumer_LLM_Data_Recipe_Guide.md",
        ROOT / "training_bundle" / "unsloth_studio" / "consumer_unsloth_studio_recipe.yaml",
        ROOT / "training_bundle" / "unsloth_studio" / "consumer_studio_seed_units.csv",
        ROOT / "training_bundle" / "unsloth_studio" / "consumer_curated_dataset.csv",
        ROOT / "training_bundle" / "nvidia_unsloth" / "setup_nvidia_linux.sh",
        ROOT / "training_bundle" / "nvidia_unsloth" / "setup_nvidia_windows.ps1",
        ROOT / "training_bundle" / "apple_silicon_mlx" / "train_consumer_llm_mlx.sh",
        ROOT / "training_bundle" / "apple_silicon_mlx" / "mlx_lora_config.yaml",
        ROOT / "training_bundle" / "ollama" / "Modelfile.consumer-llm.q8",
        ROOT / "training_bundle" / "ollama" / "Modelfile.consumer-llm.q4",
        ROOT / "training_bundle" / "ollama" / "create_ollama_model.ps1",
        ROOT / "training_bundle" / "ollama" / "create_ollama_model.sh",
        ROOT / "training_bundle" / "ollama" / "run_llamacpp_lora.sh",
        ROOT / "rag" / "consumer_citation_rag.db",
    ]:
        if ef.exists() and ef.stat().st_size > 0:
            print(f"  [OK] {ef.relative_to(ROOT)} ({ef.stat().st_size:,} bytes)")
        else:
            failures.append(f"Missing or empty: {ef}")

    if failures:
        print("\n=== VERIFICATION FAILED ===")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    print("\n=== ALL CONSUMER-LLM VERIFICATION CHECKS PASSED 100% ===")


if __name__ == "__main__":
    main()
