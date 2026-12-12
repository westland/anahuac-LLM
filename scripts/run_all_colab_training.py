#!/usr/bin/env python3
"""
Bulletproof Google Colab GPU trainer for BOTH `consumer-llm` and `gim-llm`
(unsloth/Qwen2.5-3B-Instruct-bnb-4bit rsLoRA r=32 alpha=64 -> Q8_0 + Q4_K_M GGUFs).
- Imports `unsloth` FIRST (before transformers/trl/peft) so full 2x speed & 70% VRAM patches apply!
- Auto-skips any model whose Q8_0 + Q4_K_M GGUFs are already uploaded on Hetzner (100% resumable!)
- Sends rolling per-15-step heartbeats and full tracebacks straight to Hetzner.
"""
import gc, hashlib, inspect, json, os, pathlib, shutil, subprocess, sys, time, traceback, urllib.request

STAGE_URL = os.environ["LORA_STAGE_URL"]
BASE_MODEL = "unsloth/Qwen2.5-3B-Instruct-bnb-4bit"
MAX_SEQ_LENGTH = 2048
_HISTORY = []

def report_status(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    _HISTORY.append(line)
    payload = ("\n".join(_HISTORY[-25:]) + "\n").encode("utf-8")
    try:
        req = urllib.request.Request(
            f"{STAGE_URL}/upload/colab_status.txt",
            data=payload,
            headers={"Content-Length": str(len(payload)), "Content-Type": "text/plain"},
            method="PUT",
        )
        urllib.request.urlopen(req, timeout=15).read()
    except Exception:
        pass

def get_already_uploaded() -> set:
    try:
        with urllib.request.urlopen(f"{STAGE_URL}/health", timeout=15) as r:
            d = json.loads(r.read().decode("utf-8"))
            return set((d.get("uploads") or {}).keys())
    except Exception:
        return set()

def main() -> None:
    report_status("STEP 1: Checking NVIDIA GPU & disk")
    gpu_out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader"],
        text=True,
    ).strip()
    report_status(f"GPU DETECTED: {gpu_out}")

    # Install Unsloth ONLY if not already installed in this runtime
    try:
        import importlib.util
        if importlib.util.find_spec("unsloth") is None or importlib.util.find_spec("gguf") is None:
            report_status("STEP 2: Installing Unsloth + GGUF tools")
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "--upgrade", "--no-cache-dir", "unsloth", "unsloth_zoo", "gguf", "requests"],
                check=True,
            )
        else:
            report_status("STEP 2: Unsloth already installed in runtime")
    except Exception:
        report_status("STEP 2: Installing Unsloth + GGUF tools")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--upgrade", "--no-cache-dir", "unsloth", "unsloth_zoo", "gguf", "requests"],
            check=True,
        )

    ds_dir = pathlib.Path("/content/datasets")
    ds_dir.mkdir(parents=True, exist_ok=True)
    for fn in [
        "consumer_llm_train_messages.jsonl",
        "consumer_llm_val_messages.jsonl",
        "gim_llm_train_messages.jsonl",
        "gim_llm_val_messages.jsonl",
    ]:
        dst = ds_dir / fn
        if not dst.exists() or dst.stat().st_size < 1000:
            urllib.request.urlretrieve(f"{STAGE_URL}/datasets/{fn}", dst)
    report_status("STEP 2 COMPLETE: Importing Unsloth FIRST (enabling full Triton patches)...")

    # CRITICAL: Import unsloth BEFORE transformers, trl, peft, or torch!
    import unsloth
    from unsloth import FastLanguageModel, is_bfloat16_supported
    from unsloth.chat_templates import get_chat_template, train_on_responses_only
    import requests
    import torch
    from datasets import load_dataset
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    class HeartbeatCallback(TrainerCallback):
        def __init__(self, tag: str):
            self.tag = tag
            self.t0 = time.time()

        def on_log(self, args, state, control, logs=None, **kwargs):
            loss = (logs or {}).get("loss") or (logs or {}).get("eval_loss")
            pct = 100.0 * state.global_step / max(state.max_steps, 1)
            el = (time.time() - self.t0) / 60.0
            report_status(f"[{self.tag}] step={state.global_step}/{state.max_steps} ({pct:.0f}%) loss={loss} elapsed={el:.1f}m")

    def upload_gguf(local_path: pathlib.Path, remote_name: str) -> dict:
        sz = local_path.stat().st_size
        sha = hashlib.sha256()
        with local_path.open("rb") as f:
            for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
                sha.update(chunk)
        local_sha = sha.hexdigest()
        report_status(f"UPLOADING {remote_name} ({sz/1e9:.2f} GB, sha256={local_sha[:12]})")
        t0 = time.time()
        for attempt in range(3):
            try:
                with local_path.open("rb") as f:
                    resp = requests.put(
                        f"{STAGE_URL}/upload/{remote_name}",
                        data=f,
                        headers={"Content-Length": str(sz), "Content-Type": "application/octet-stream"},
                        timeout=1200,
                    )
                resp.raise_for_status()
                j = resp.json()
                assert j.get("sha256") == local_sha, f"SHA mismatch: {j}"
                report_status(f"UPLOADED OK {remote_name} in {time.time()-t0:.1f}s ({sz/1e9:.2f} GB)")
                return j
            except Exception as e:
                report_status(f"Upload attempt {attempt+1} failed for {remote_name}: {e}")
                time.sleep(5)
        raise RuntimeError(f"Failed to upload {remote_name}")

    def train_one(model_tag: str, train_fn: str, val_fn: str, smoke_sys: str, smoke_q: str) -> dict:
        already = get_already_uploaded()
        q8_name = f"{model_tag}-3b-Q8_0.gguf"
        q4_name = f"{model_tag}-3b-Q4_K_M.gguf"
        if q8_name in already and q4_name in already:
            report_status(f"[{model_tag}] ALREADY UPLOADED ON HETZNER — SKIPPING!")
            return {q8_name: {"skipped": True}, q4_name: {"skipped": True}}

        t_start = time.time()
        report_status(f"TRAINING START: {model_tag} on {BASE_MODEL}")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=BASE_MODEL,
            max_seq_length=MAX_SEQ_LENGTH,
            dtype=None,
            load_in_4bit=True,
        )
        tokenizer = get_chat_template(tokenizer, chat_template="qwen-2.5")
        model = FastLanguageModel.get_peft_model(
            model,
            r=32,
            lora_alpha=64,
            lora_dropout=0,
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            use_gradient_checkpointing="unsloth",
            use_rslora=True,
            random_state=42,
        )
        ds = load_dataset("json", data_files={"train": f"/content/datasets/{train_fn}", "validation": f"/content/datasets/{val_fn}"})
        ds = ds.map(
            lambda b: {"text": [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False) for m in b["messages"]]},
            batched=True,
        )
        report_status(f"[{model_tag}] Loaded train={len(ds['train'])} val={len(ds['validation'])} bf16={is_bfloat16_supported()}")

        out_dir = pathlib.Path(f"/content/out_{model_tag}")
        if out_dir.exists():
            shutil.rmtree(out_dir)

        cfg_params = set(inspect.signature(SFTConfig.__init__).parameters)
        cfg_kwargs = dict(
            output_dir=str(out_dir / "ckpt"),
            dataset_text_field="text",
            packing=False,
            group_by_length=True,
            per_device_train_batch_size=2,
            per_device_eval_batch_size=2,
            gradient_accumulation_steps=8,
            num_train_epochs=2,
            learning_rate=2e-4,
            lr_scheduler_type="cosine",
            weight_decay=0.01,
            optim="adamw_8bit",
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            logging_steps=15,
            eval_strategy="epoch",
            save_strategy="no",
            seed=42,
            report_to="none",
        )
        if "max_seq_length" in cfg_params:
            cfg_kwargs["max_seq_length"] = MAX_SEQ_LENGTH
        elif "max_length" in cfg_params:
            cfg_kwargs["max_length"] = MAX_SEQ_LENGTH
        if "warmup_steps" in cfg_params:
            cfg_kwargs["warmup_steps"] = 15
        elif "warmup_ratio" in cfg_params:
            cfg_kwargs["warmup_ratio"] = 0.06
        cfg_kwargs = {k: v for k, v in cfg_kwargs.items() if k in cfg_params}

        tr_params = set(inspect.signature(SFTTrainer.__init__).parameters)
        tr_kwargs = dict(
            model=model,
            train_dataset=ds["train"],
            eval_dataset=ds["validation"],
            args=SFTConfig(**cfg_kwargs),
            callbacks=[HeartbeatCallback(model_tag)],
        )
        if "processing_class" in tr_params:
            tr_kwargs["processing_class"] = tokenizer
        else:
            tr_kwargs["tokenizer"] = tokenizer

        trainer = SFTTrainer(**tr_kwargs)
        trainer = train_on_responses_only(
            trainer,
            instruction_part="<|im_start|>user\n",
            response_part="<|im_start|>assistant\n",
        )
        report_status(f"[{model_tag}] Starting trainer.train() (2 epochs, Unsloth optimized)...")
        res = trainer.train()
        ev = trainer.evaluate()
        report_status(f"[{model_tag}] TRAIN DONE train_loss={res.training_loss:.4f} eval_loss={ev.get('eval_loss',0):.4f} in {(time.time()-t_start)/60:.1f}m")

        FastLanguageModel.for_inference(model)
        inp = tokenizer.apply_chat_template(
            [{"role": "system", "content": smoke_sys}, {"role": "user", "content": smoke_q}],
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(model.device)
        gen = model.generate(input_ids=inp, max_new_tokens=140, temperature=0.3, top_p=0.9)
        sample = tokenizer.decode(gen[0][inp.shape[1]:], skip_special_tokens=True).strip()
        print(f"[{model_tag}] SMOKE TEST:\n{sample}\n", flush=True)

        report_status(f"[{model_tag}] Exporting merged Q8_0 + Q4_K_M GGUF...")
        gguf_dir = out_dir / "gguf"
        model.save_pretrained_gguf(str(gguf_dir), tokenizer, quantization_method=["q8_0", "q4_k_m"])

        uploaded = {}
        cands = list(gguf_dir.rglob("*.gguf")) + list(out_dir.rglob("*.gguf")) + list(pathlib.Path("/content").glob("*.gguf"))
        seen = set()
        for g in sorted(cands):
            if not g.exists() or g.resolve() in seen:
                continue
            seen.add(g.resolve())
            low = g.name.lower()
            if "q8_0" in low:
                rname = q8_name
            elif "q4_k_m" in low:
                rname = q4_name
            else:
                continue
            if rname not in uploaded:
                uploaded[rname] = upload_gguf(g, rname)

        assert len(uploaded) == 2, f"Missing GGUFs for {model_tag}; found={[str(x) for x in cands]} uploaded={uploaded}"

        del trainer, model, tokenizer, ds
        gc.collect()
        torch.cuda.empty_cache()
        shutil.rmtree(out_dir, ignore_errors=True)
        for stray in pathlib.Path("/content").glob("*.gguf"):
            stray.unlink(missing_ok=True)
        report_status(f"[{model_tag}] FINISHED & CLEANED UP in {(time.time()-t_start)/60:.1f}m")
        return uploaded

    r1 = train_one(
        "consumer-llm",
        "consumer_llm_train_messages.jsonl",
        "consumer_llm_val_messages.jsonl",
        "Eres consumer-llm, experto en mercado mexicano (INEGI + pulse-mexico) e ideación (GIM 3e Cap. 1-6).",
        "Resume el mercado de suministro de agua (CCIF 0441) en México según ENIGH 2024 y pulse-mexico.com.",
    )
    r2 = train_one(
        "gim-llm",
        "gim_llm_train_messages.jsonl",
        "gim_llm_val_messages.jsonl",
        "Eres gim-llm, experto bilingüe en Global Innovation Management 3e / Gestión Global de la Innovación 3e.",
        "Explica el Flujo de Innovación de 5 Etapas de Westland y la sustracción de características del Capítulo 2.",
    )
    summary = json.dumps({"consumer_llm": r1, "gim_llm": r2, "status": "ALL_FOUR_GGUFS_UPLOADED_OK"}, indent=2)
    req = urllib.request.Request(
        f"{STAGE_URL}/upload/done_summary.json",
        data=summary.encode("utf-8"),
        headers={"Content-Length": str(len(summary.encode("utf-8"))), "Content-Type": "application/json"},
        method="PUT",
    )
    urllib.request.urlopen(req, timeout=15).read()
    report_status("ALL_FOUR_GGUFS_UPLOADED_OK")
    print(summary, flush=True)

if __name__ == "__main__":
    try:
        main()
    except Exception:
        tb = traceback.format_exc()
        report_status("COLAB_ERROR:\n" + tb[-1400:])
        raise
