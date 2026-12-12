#!/usr/bin/env python3
"""
Turnkey Unsloth QLoRA/LoRA Fine-Tuning & Q8_0 GGUF Export Script for `consumer-llm`
Base Model: Qwen/Qwen2.5-7B-Instruct (Bilingual Latin American Spanish + English)
Grounded strictly in: 9 official INEGI Mexico datasets (ENIGH 2024, ENG 2025,
Censos Económicos 2024, DENUE 2026, EMEC, IMCP, ENDUTIH 2025, ENCO, INPC) +
live pulse-mexico.com / MexicoConsumerPulse scraped consumer voice.

Exports:
  1. Merged Q8_0 GGUF (~8.1 GB) — RECOMMENDED for maximum LoRA fidelity in Ollama 0.34.1+
  2. Optional Q4_K_M GGUF (~4.7 GB) via --export-q4 for 8-16 GB RAM laptops
  3. Standalone LoRA adapter (for `llama-server --lora` hot-swapping alongside gim-llm!)
  4. Ready-to-run Ollama `Modelfile`
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from datasets import load_dataset
from unsloth import FastLanguageModel, is_bfloat16_supported
from unsloth.chat_templates import get_chat_template, train_on_responses_only
from trl import SFTConfig, SFTTrainer

CONSUMER_SYSTEM_PROMPT = (
    "You are consumer-llm, an expert Mexican consumer-market intelligence and "
    "venture-ideation coach combining: (1) official INEGI datasets (ENIGH 2024, "
    "ENG 2025, Censos Económicos 2024, DENUE 2026 across 32 states, EMEC 2008-2026, "
    "IMCP 2015-2026, ENDUTIH 2025, ENCO 2015-2026, INPC), (2) live scraped Mexican "
    "consumer voice from pulse-mexico.com and MexicoConsumerPulse (Reddit, Facebook, "
    "WhatsApp, X/Twitter, Mercado Libre reviews, and Mérida peer-city arbitrage "
    "benchmarks), and (3) the ideation, product-architecture, business-model, "
    "service-platform, channel, and market-entry frameworks from Chapters 1-6 of "
    "J. Christopher Westland's Global Innovation Management (3rd Edition) and "
    "Gestión Global de la Innovación (3.ª edición). Organize market evidence clearly "
    "by CCIF/COICOP product classes and SCIAN industry codes while coaching founders "
    "through Westland's Five-Stage Innovation Workflow, Feature Maps, Morphological "
    "Boxes, Consumption Chains, and Entrance Strategies. Always respond in the user's "
    "language (Latin American Spanish or English). Never fabricate figures, page "
    "numbers, or municipal counts not grounded in the data or attached Citation-RAG context."
)


def write_ollama_modelfile(gguf_path: Path, out_modelfile: Path) -> None:
    content = f'''FROM ./{gguf_path.name}

TEMPLATE """{{{{- if .System }}}}<|im_start|>system
{{{{ .System }}}}<|im_end|>
{{{{- end }}}}
{{{{- range .Messages }}}}
{{{{- if eq .Role "user" }}}}<|im_start|>user
{{{{ .Content }}}}<|im_end|>
{{{{- else if eq .Role "assistant" }}}}<|im_start|>assistant
{{{{ .Content }}}}<|im_end|>
{{{{- end }}}}
{{{{- end }}}}<|im_start|>assistant
"""

SYSTEM """{CONSUMER_SYSTEM_PROMPT}"""

PARAMETER temperature 0.30
PARAMETER top_p 0.90
PARAMETER repeat_penalty 1.08
PARAMETER num_ctx 8192
PARAMETER stop "<|im_start|>"
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|endoftext|>"
'''
    out_modelfile.write_text(content, encoding="utf-8")


def run_smoke_tests(model, tokenizer) -> None:
    FastLanguageModel.for_inference(model)
    prompts = [
        "¿Qué tamaño de mercado tiene el suministro de agua (CCIF 0441) en ENIGH 2024 y qué dolores reales reportan los consumidores en pulse-mexico.com?",
        "Analyze Mexico's e-commerce adoption in ENDUTIH 2025, top categories bought online, and main barriers among non-buyers.",
        "Compara el comercio al por menor de abarrotes (SCIAN 4611) frente a tiendas de autoservicio (SCIAN 4621) en DENUE 2026 y Censos Económicos 2024.",
        "What are the highest-priority Mérida peer-city arbitrage SCIAN gaps compared to Querétaro, San Pedro Garza García, and Zapopan?",
    ]
    print("\n" + "=" * 72)
    print("POST-TRAINING BILINGUAL SMOKE TEST (EN + ES)")
    print("=" * 72)
    for idx, q in enumerate(prompts, 1):
        msgs = [{"role": "system", "content": CONSUMER_SYSTEM_PROMPT}, {"role": "user", "content": q}]
        inputs = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(input_ids=inputs, max_new_tokens=280, temperature=0.30, top_p=0.90, repetition_penalty=1.08, use_cache=True)
        gen = tokenizer.decode(outputs[0][inputs.shape[1] :], skip_special_tokens=True).strip()
        print(f"\n[Test {idx}] USER: {q}\n[Test {idx}] consumer-llm:\n{gen}\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train consumer-llm with Unsloth + Q8_0 GGUF export")
    p.add_argument("--base-model", default="unsloth/Qwen2.5-7B-Instruct-bnb-4bit")
    p.add_argument("--train-file", required=True)
    p.add_argument("--val-file", required=True)
    p.add_argument("--output-dir", default="../../outputs/consumer-llm-qwen2.5-7b")
    p.add_argument("--max-seq-length", type=int, default=4096)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-4bit", action="store_true")
    p.add_argument("--export-q4", action="store_true")
    p.add_argument("--export-merged-16bit", action="store_true")
    p.add_argument("--skip-gguf", action="store_true")
    p.add_argument("--skip-smoke-test", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    lora_dir = out_dir / "lora_adapter"
    gguf_dir = out_dir / "gguf"
    gguf_dir.mkdir(parents=True, exist_ok=True)

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU 0: {props.name} | VRAM: {props.total_memory / (1024**3):.1f} GB | bf16={is_bfloat16_supported()}")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base_model,
        max_seq_length=args.max_seq_length,
        dtype=None,
        load_in_4bit=not args.no_4bit,
    )
    tokenizer = get_chat_template(tokenizer, chat_template="qwen-2.5")

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",
        use_rslora=True,
        random_state=args.seed,
    )

    ds = load_dataset("json", data_files={"train": args.train_file, "validation": args.val_file})
    ds = ds.map(
        lambda batch: {"text": [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False) for m in batch["messages"]]},
        batched=True,
    )
    print(f"Train rows: {len(ds['train'])} | Validation rows: {len(ds['validation'])}")

    steps_per_epoch = max(1, len(ds["train"]) // (args.batch_size * args.grad_accum))
    eval_steps = max(20, steps_per_epoch // 2)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        args=SFTConfig(
            output_dir=str(out_dir / "checkpoints"),
            dataset_text_field="text",
            max_seq_length=args.max_seq_length,
            dataset_num_proc=2,
            packing=False,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            warmup_ratio=0.06,
            lr_scheduler_type="cosine",
            weight_decay=0.01,
            optim="adamw_8bit",
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            logging_steps=10,
            eval_strategy="steps",
            eval_steps=eval_steps,
            save_strategy="steps",
            save_steps=eval_steps,
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            seed=args.seed,
            report_to="none",
        ),
    )

    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )

    train_result = trainer.train()
    eval_metrics = trainer.evaluate()
    summary = {
        "base_model": args.base_model,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "epochs": args.epochs,
        "train_loss": float(train_result.training_loss),
        "eval_loss": float(eval_metrics.get("eval_loss", 0.0)),
        "train_runtime_sec": float(train_result.metrics.get("train_runtime", 0.0)),
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== TRAINING SUMMARY ===\n", json.dumps(summary, indent=2))

    model.save_pretrained(str(lora_dir))
    tokenizer.save_pretrained(str(lora_dir))

    if not args.skip_smoke_test:
        run_smoke_tests(model, tokenizer)

    if args.export_merged_16bit:
        model.save_pretrained_merged(str(out_dir / "merged_16bit"), tokenizer, save_method="merged_16bit")

    if not args.skip_gguf:
        quants = ["q8_0"] + (["q4_k_m"] if args.export_q4 else [])
        print(f"Merging LoRA into base weights & exporting GGUF ({quants}) -> {gguf_dir} ...")
        model.save_pretrained_gguf(str(gguf_dir), tokenizer, quantization_method=quants)
        for gguf_file in sorted(gguf_dir.glob("*.gguf")):
            tag = "q8" if "q8_0" in gguf_file.name.lower() else "q4"
            mf = gguf_dir / f"Modelfile.consumer-llm.{tag}"
            write_ollama_modelfile(gguf_file, mf)
            print(f"Ready for Ollama: ollama create consumer-llm -f {mf}")


if __name__ == "__main__":
    main()
