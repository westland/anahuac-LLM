#!/usr/bin/env python3
"""
Turnkey Unsloth QLoRA/LoRA Fine-Tuning & Q8_0 GGUF Export Script for `gim-llm`
Base Model: Qwen/Qwen2.5-7B-Instruct (Bilingual EN + Latin American Spanish)
Grounded in: J. Christopher Westland's Global Innovation Management (3rd Ed.)
             and Gestión Global de la Innovación (3.ª edición).

Features:
  - Uses Unsloth FastLanguageModel (~70% lower VRAM, 2x faster training)
  - Assistant-only loss masking via `train_on_responses_only` (Qwen2.5 ChatML)
  - Rank-stabilized LoRA (r=32, alpha=64, rsLoRA) across all attention + MLP projections
  - Validation loss tracking with automatic best-checkpoint selection
  - Exports:
      1. Merged Q8_0 GGUF (~8.1 GB) — RECOMMENDED for maximum LoRA fidelity in Ollama 0.34.1+
      2. Optional Q4_K_M GGUF (~4.7 GB) via --export-q4 for 8-16 GB RAM laptops
      3. Standalone LoRA adapter (for `llama-server --lora` hot-swapping)
      4. Ready-to-run Ollama `Modelfile`
  - Built-in bilingual (EN + ES) post-training smoke test

Example (single NVIDIA GPU with 12-24+ GB VRAM, e.g. RTX 5060 Ti / 4090 / Titan RTX / L4 / T4):
  python train_gim_llm_unsloth.py \
      --train-file ../../dataset/gim_llm_train_messages.jsonl \
      --val-file ../../dataset/gim_llm_val_messages.jsonl \
      --output-dir ../../outputs/gim-llm-qwen2.5-7b \
      --epochs 3 --batch-size 2 --grad-accum 8

Example (Dual-GPU box like clawinc — pin strictly to GPU 1 so Ollama on GPU 0 stays untouched):
  CUDA_VISIBLE_DEVICES=1 python train_gim_llm_unsloth.py \
      --train-file ../../dataset/gim_llm_train_messages.jsonl \
      --val-file ../../dataset/gim_llm_val_messages.jsonl \
      --output-dir ../../outputs/gim-llm-qwen2.5-7b
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from datasets import load_dataset
from unsloth import FastLanguageModel, is_bfloat16_supported
from unsloth.chat_templates import get_chat_template, train_on_responses_only
from trl import SFTConfig, SFTTrainer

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

SYSTEM """{GIM_SYSTEM_PROMPT}"""

PARAMETER temperature 0.35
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
        "Explain Westland's Five-Stage Innovation Workflow and why the 3rd Edition uses it instead of the Business Model Canvas.",
        "How does the Law of Feature Decay affect Basic, Differentiator, and Exciter features over a product's lifecycle?",
        "Explícame qué es la tokenómica de la IA y en qué se diferencian sus márgenes brutos del SaaS tradicional según el libro.",
        "Soy estudiante en Mérida con una idea de logística para talleres de calzado en Ticul. Evalúa mi idea usando el flujo de cinco etapas.",
    ]
    print("\n" + "=" * 72)
    print("POST-TRAINING BILINGUAL SMOKE TEST (EN + ES)")
    print("=" * 72)
    for idx, q in enumerate(prompts, 1):
        msgs = [
            {"role": "system", "content": GIM_SYSTEM_PROMPT},
            {"role": "user", "content": q},
        ]
        inputs = tokenizer.apply_chat_template(
            msgs,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                input_ids=inputs,
                max_new_tokens=280,
                temperature=0.35,
                top_p=0.90,
                repetition_penalty=1.08,
                use_cache=True,
            )
        gen = tokenizer.decode(
            outputs[0][inputs.shape[1] :], skip_special_tokens=True
        ).strip()
        print(f"\n[Test {idx}] USER: {q}")
        print(f"[Test {idx}] gim-llm:\n{gen}\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train gim-llm with Unsloth + Q8_0 GGUF export")
    p.add_argument(
        "--base-model",
        default="unsloth/Qwen2.5-7B-Instruct-bnb-4bit",
        help="Unsloth/HF model ID (use Qwen/Qwen2.5-7B-Instruct with --no-4bit on 24GB+ GPUs)",
    )
    p.add_argument("--train-file", required=True, help="Path to gim_llm_train_messages.jsonl")
    p.add_argument("--val-file", required=True, help="Path to gim_llm_val_messages.jsonl")
    p.add_argument("--output-dir", default="./outputs/gim-llm-qwen2.5-7b")
    p.add_argument("--max-seq-length", type=int, default=4096)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8, help="Effective batch = batch_size * grad_accum (16 recommended)")
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-4bit", action="store_true", help="Load full 16-bit LoRA (requires >=24 GB VRAM)")
    p.add_argument("--export-q4", action="store_true", help="Also export Q4_K_M GGUF (~4.7 GB) alongside Q8_0")
    p.add_argument("--export-merged-16bit", action="store_true", help="Also keep merged HF 16-bit safetensors")
    p.add_argument("--skip-gguf", action="store_true", help="Save LoRA adapter only without GGUF conversion")
    p.add_argument("--skip-smoke-test", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    lora_dir = out_dir / "lora_adapter"
    gguf_dir = out_dir / "gguf"
    gguf_dir.mkdir(parents=True, exist_ok=True)

    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(
            f"GPU 0: {props.name} | VRAM: {props.total_memory / (1024**3):.1f} GB | "
            f"Compute Cap: {props.major}.{props.minor} | bf16={is_bfloat16_supported()}"
        )

    load_in_4bit = not args.no_4bit
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base_model,
        max_seq_length=args.max_seq_length,
        dtype=None,  # Auto-detects bf16 on Ampere/Ada/Blackwell, fp16 on Turing/Volta
        load_in_4bit=load_in_4bit,
    )

    tokenizer = get_chat_template(tokenizer, chat_template="qwen-2.5")

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0,
        bias="none",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        use_gradient_checkpointing="unsloth",
        use_rslora=True,
        random_state=args.seed,
    )

    ds = load_dataset(
        "json",
        data_files={"train": args.train_file, "validation": args.val_file},
    )

    def format_chat(batch):
        texts = [
            tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False
            )
            for msgs in batch["messages"]
        ]
        return {"text": texts}

    ds = ds.map(format_chat, batched=True)
    print(f"Train rows: {len(ds['train'])} | Validation rows: {len(ds['validation'])}")

    steps_per_epoch = max(1, len(ds["train"]) // (args.batch_size * args.grad_accum))
    eval_steps = max(20, steps_per_epoch // 2)

    training_args = SFTConfig(
        output_dir=str(out_dir / "checkpoints"),
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        dataset_num_proc=2,
        packing=False,  # Keep False when using train_on_responses_only for exact loss masking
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
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        args=training_args,
    )

    # Mask loss strictly on assistant turns so gradients reinforce Westland's answers
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )

    print("Starting Unsloth LoRA fine-tuning...")
    train_result = trainer.train()
    eval_metrics = trainer.evaluate()

    summary = {
        "base_model": args.base_model,
        "load_in_4bit": load_in_4bit,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "epochs": args.epochs,
        "train_loss": float(train_result.training_loss),
        "eval_loss": float(eval_metrics.get("eval_loss", 0.0)),
        "train_runtime_sec": float(train_result.metrics.get("train_runtime", 0.0)),
    }
    (out_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("\n=== TRAINING SUMMARY ===")
    print(json.dumps(summary, indent=2))

    # 1. Save standalone LoRA adapter (tiny ~160 MB, reusable for llama.cpp --lora)
    model.save_pretrained(str(lora_dir))
    tokenizer.save_pretrained(str(lora_dir))
    print(f"Saved standalone LoRA adapter -> {lora_dir}")

    # 2. Optional smoke tests before GGUF export
    if not args.skip_smoke_test:
        run_smoke_tests(model, tokenizer)

    # 3. Optional merged 16-bit HF checkpoint (merge_and_unload equivalent)
    if args.export_merged_16bit:
        merged_dir = out_dir / "merged_16bit"
        model.save_pretrained_merged(
            str(merged_dir), tokenizer, save_method="merged_16bit"
        )
        print(f"Saved merged 16-bit HuggingFace weights -> {merged_dir}")

    # 4. Merge & Export to Q8_0 GGUF (recommended) + optional Q4_K_M GGUF for Ollama 0.34.1+
    if not args.skip_gguf:
        quants = ["q8_0"]
        if args.export_q4:
            quants.append("q4_k_m")
        print(f"Merging LoRA into base model and exporting GGUF ({quants}) -> {gguf_dir} ...")
        model.save_pretrained_gguf(
            str(gguf_dir),
            tokenizer,
            quantization_method=quants,
        )
        # Generate matching Ollama Modelfiles for every exported GGUF
        for gguf_file in sorted(gguf_dir.glob("*.gguf")):
            tag = "q8" if "q8_0" in gguf_file.name.lower() else "q4"
            mf = gguf_dir / f"Modelfile.gim-llm.{tag}"
            write_ollama_modelfile(gguf_file, mf)
            print(f"Ready for Ollama: ollama create gim-llm -f {mf}")


if __name__ == "__main__":
    main()
