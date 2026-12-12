#!/usr/bin/env python3
"""
Set up a temporary, token-authenticated HTTPS streaming staging bridge on Hetzner
(https://89.167.22.10.sslip.io/_lora_stage/<TOKEN>/) to:
  1. Serve the 4 curated JSONL training datasets (~11.9 MB) directly to Google Colab, and
  2. Receive the trained merged LoRA GGUF files (`consumer-llm` & `gim-llm`, Q8_0 + Q4_K_M)
     via zero-RAM chunked streaming PUT to `/var/tmp/lora_stage/uploads/`.

Also generates `train_both_consumer_and_gim_3b_colab.ipynb` ready to run on Colab GPU.
Will be completely removed & wiped via `--teardown` after Chicago Ollama upload completes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import sys
from pathlib import Path
import httpx
import paramiko

ROOT = Path(__file__).resolve().parent.parent
TOKEN_FILE = ROOT / ".colab_stage_token.json"
NB_OUT = ROOT / "train_both_consumer_and_gim_3b_colab.ipynb"

HETZNER_HOST = "89.167.22.10"
HETZNER_USER = "root"
HETZNER_PASS = os.environ["HETZNER_SSH_PASSWORD"]

DATASETS = {
    "consumer_llm_train_messages.jsonl": ROOT / "consumer_llm" / "dataset" / "consumer_llm_train_messages.jsonl",
    "consumer_llm_val_messages.jsonl": ROOT / "consumer_llm" / "dataset" / "consumer_llm_val_messages.jsonl",
    "gim_llm_train_messages.jsonl": ROOT / "dataset" / "gim_llm_train_messages.jsonl",
    "gim_llm_val_messages.jsonl": ROOT / "dataset" / "gim_llm_val_messages.jsonl",
}

STAGE_SERVER_PY = r'''#!/usr/bin/env python3
"""Tiny zero-RAM streaming HTTP staging receiver for temporary Colab LoRA transfer."""
import hashlib
import json
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

TOKEN = os.environ["LORA_STAGE_TOKEN"]
BASE = Path("/var/tmp/lora_stage")
DS_DIR = BASE / "datasets"
UP_DIR = BASE / "uploads"
DS_DIR.mkdir(parents=True, exist_ok=True)
UP_DIR.mkdir(parents=True, exist_ok=True)
SAFE_NAME = re.compile(r"^[A-Za-z0-9._-]{1,120}$")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send_json(self, code: int, obj: dict) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _check_path(self):
        parts = [p for p in self.path.split("?")[0].split("/") if p]
        # Expect: _lora_stage / <TOKEN> / <action> / [filename]
        if len(parts) < 3 or parts[0] != "_lora_stage" or parts[1] != TOKEN:
            self._send_json(403, {"error": "forbidden"})
            return None
        return parts[2:]

    def do_GET(self):
        rest = self._check_path()
        if rest is None:
            return
        if rest == ["health"]:
            ups = {}
            for p in sorted(UP_DIR.glob("*")):
                if p.is_file():
                    ups[p.name] = p.stat().st_size
            self._send_json(200, {"ok": True, "datasets": sorted(p.name for p in DS_DIR.glob("*")), "uploads": ups})
            return
        if len(rest) == 2 and rest[0] == "datasets" and SAFE_NAME.match(rest[1]):
            fp = DS_DIR / rest[1]
            if not fp.exists():
                self._send_json(404, {"error": "not found"})
                return
            sz = fp.stat().st_size
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(sz))
            self.end_headers()
            with fp.open("rb") as f:
                while True:
                    buf = f.read(1024 * 1024)
                    if not buf:
                        break
                    self.wfile.write(buf)
            return
        self._send_json(404, {"error": "bad route"})

    def do_PUT(self):
        rest = self._check_path()
        if rest is None:
            return
        if len(rest) != 2 or rest[0] != "upload" or not SAFE_NAME.match(rest[1]):
            self._send_json(400, {"error": "bad upload path"})
            return
        clen = int(self.headers.get("Content-Length", "0"))
        if clen <= 0:
            self._send_json(411, {"error": "Content-Length required"})
            return
        dst = UP_DIR / rest[1]
        tmp = UP_DIR / (rest[1] + ".part")
        h = hashlib.sha256()
        rem = clen
        with tmp.open("wb") as f:
            while rem > 0:
                chunk = self.rfile.read(min(rem, 4 * 1024 * 1024))
                if not chunk:
                    break
                f.write(chunk)
                h.update(chunk)
                rem -= len(chunk)
        if rem != 0:
            tmp.unlink(missing_ok=True)
            self._send_json(400, {"error": f"truncated upload ({rem} bytes missing)"})
            return
        tmp.replace(dst)
        self._send_json(200, {"ok": True, "file": dst.name, "bytes": clen, "sha256": h.hexdigest()})

    def log_message(self, fmt, *args):
        print("[LORA-STAGE]", fmt % args, flush=True)


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", 8099), Handler)
    print("Temporary LoRA stage server listening on 127.0.0.1:8099", flush=True)
    srv.serve_forever()
'''

NGINX_SNIPPET = """    # BEGIN LORA_STAGE_TMP
    location /_lora_stage/ {
        proxy_pass http://127.0.0.1:8099/_lora_stage/;
        proxy_http_version 1.1;
        proxy_request_buffering off;
        proxy_buffering off;
        client_max_body_size 6G;
        proxy_connect_timeout 300s;
        proxy_read_timeout 1800s;
        proxy_send_timeout 1800s;
    }
    # END LORA_STAGE_TMP
"""


def run(ssh: paramiko.SSHClient, cmd: str, check: bool = True) -> str:
    _, out, err = ssh.exec_command(cmd)
    code = out.channel.recv_exit_status()
    so = out.read().decode("utf-8", "ignore").strip()
    se = err.read().decode("utf-8", "ignore").strip()
    if check and code != 0:
        raise RuntimeError(f"Failed ({code}): {cmd}\n{so}\n{se}")
    return so


def teardown() -> None:
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(HETZNER_HOST, username=HETZNER_USER, password=HETZNER_PASS, timeout=20)
    run(ssh, "systemctl stop lora-stage-tmp 2>/dev/null || true; rm -f /etc/systemd/system/lora-stage-tmp.service; systemctl daemon-reload")
    sftp = ssh.open_sftp()
    with sftp.open("/etc/nginx/sites-enabled/sslip-llm.conf", "r") as f:
        conf = f.read().decode("utf-8", "ignore")
    if "# BEGIN LORA_STAGE_TMP" in conf:
        a = conf.index("    # BEGIN LORA_STAGE_TMP")
        b = conf.index("# END LORA_STAGE_TMP\n") + len("# END LORA_STAGE_TMP\n")
        conf = conf[:a] + conf[b:]
        with sftp.open("/etc/nginx/sites-enabled/sslip-llm.conf", "w") as f:
            f.write(conf)
    sftp.close()
    run(ssh, "nginx -t && systemctl reload nginx")
    run(ssh, "rm -rf /var/tmp/lora_stage")
    ssh.close()
    TOKEN_FILE.unlink(missing_ok=True)
    print("Temporary LoRA staging bridge cleanly removed & wiped.")


def write_unified_colab_notebook(base_url: str) -> None:
    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Train & Export BOTH `consumer-llm` + `gim-llm` (`Qwen2.5-3B-Instruct` rsLoRA -> `Q8_0` & `Q4_K_M` GGUF)\n",
                    "\n",
                    "Automated Colab GPU notebook (fits comfortably on **Free T4 15 GB / 12.7 GB RAM** as well as L4 / A100):\n",
                    "1. Downloads all 4 curated bilingual datasets (`consumer_llm` 2,152 train / 136 val; `gim_llm` 1,871 train / 113 val)\n",
                    "2. Fine-tunes **`consumer-llm`** (`unsloth/Qwen2.5-3B-Instruct-bnb-4bit`, rsLoRA `r=32, alpha=64`, 3 epochs, assistant-only loss) -> exports `Q8_0` + `Q4_K_M` GGUFs -> uploads directly to Hetzner staging\n",
                    "3. Fine-tunes **`gim-llm`** (`unsloth/Qwen2.5-3B-Instruct-bnb-4bit`, rsLoRA `r=32, alpha=64`, 3 epochs, assistant-only loss) -> exports `Q8_0` + `Q4_K_M` GGUFs -> uploads directly to Hetzner staging\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "#@title 1. Verify NVIDIA GPU, Install Unsloth & Download Curated Datasets\n",
                    "import os, subprocess, urllib.request, json, pathlib\n",
                    "\n",
                    "STAGE_URL = " + json.dumps(base_url) + "\n",
                    "\n",
                    "print('=== GPU CHECK ===')\n",
                    "subprocess.run(['nvidia-smi'], check=True)\n",
                    "subprocess.run(['df', '-h', '/content'], check=False)\n",
                    "\n",
                    "print('\\n=== INSTALLING UNSLOTH (Colab-safe) ===')\n",
                    "subprocess.run(['pip', 'install', '-q', '--upgrade', '--no-cache-dir', 'unsloth', 'unsloth_zoo', 'gguf'], check=True)\n",
                    "\n",
                    "DS_DIR = pathlib.Path('/content/datasets')\n",
                    "DS_DIR.mkdir(parents=True, exist_ok=True)\n",
                    "for fn in [\n",
                    "    'consumer_llm_train_messages.jsonl',\n",
                    "    'consumer_llm_val_messages.jsonl',\n",
                    "    'gim_llm_train_messages.jsonl',\n",
                    "    'gim_llm_val_messages.jsonl',\n",
                    "]:\n",
                    "    dst = DS_DIR / fn\n",
                    "    urllib.request.urlretrieve(f'{STAGE_URL}/datasets/{fn}', dst)\n",
                    "    print(f'Downloaded {fn}: {dst.stat().st_size/1e6:.2f} MB')\n",
                    "\n",
                    "print('\\nREADY_FOR_TRAINING=OK')\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "#@title 2. Define Reusable Unsloth 3B rsLoRA Trainer + Streaming GGUF Uploader\n",
                    "import gc, hashlib, json, os, pathlib, shutil, time, urllib.request\n",
                    "import torch\n",
                    "from datasets import load_dataset\n",
                    "from trl import SFTConfig, SFTTrainer\n",
                    "from unsloth import FastLanguageModel, is_bfloat16_supported\n",
                    "from unsloth.chat_templates import get_chat_template, train_on_responses_only\n",
                    "\n",
                    "STAGE_URL = " + json.dumps(base_url) + "\n",
                    "BASE_MODEL = 'unsloth/Qwen2.5-3B-Instruct-bnb-4bit'\n",
                    "MAX_SEQ_LENGTH = 2048\n",
                    "\n",
                    "def upload_gguf_streaming(local_path: pathlib.Path, remote_name: str) -> dict:\n",
                    "    import requests\n",
                    "    sz = local_path.stat().st_size\n",
                    "    sha = hashlib.sha256()\n",
                    "    with local_path.open('rb') as f:\n",
                    "        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):\n",
                    "            sha.update(chunk)\n",
                    "    local_sha = sha.hexdigest()\n",
                    "    print(f'Uploading {remote_name} ({sz/1e9:.2f} GB, sha256={local_sha[:12]}...) -> Hetzner...', flush=True)\n",
                    "    t0 = time.time()\n",
                    "    for attempt in range(3):\n",
                    "        try:\n",
                    "            with local_path.open('rb') as f:\n",
                    "                resp = requests.put(\n",
                    "                    f'{STAGE_URL}/upload/{remote_name}',\n",
                    "                    data=f,\n",
                    "                    headers={'Content-Length': str(sz), 'Content-Type': 'application/octet-stream'},\n",
                    "                    timeout=1200,\n",
                    "                )\n",
                    "            resp.raise_for_status()\n",
                    "            j = resp.json()\n",
                    "            assert j.get('sha256') == local_sha, f'SHA mismatch: {j}'\n",
                    "            print(f'  UPLOADED OK in {time.time()-t0:.1f}s -> {j}', flush=True)\n",
                    "            return j\n",
                    "        except Exception as e:\n",
                    "            print(f'  Upload attempt {attempt+1} error: {e}', flush=True)\n",
                    "            time.sleep(5)\n",
                    "    raise RuntimeError(f'Failed to upload {remote_name}')\n",
                    "\n",
                    "def train_export_and_upload(model_tag: str, train_fn: str, val_fn: str, smoke_sys: str, smoke_q: str):\n",
                    "    t_all = time.time()\n",
                    "    print(f'\\n==================== TRAINING {model_tag} ====================', flush=True)\n",
                    "    model, tokenizer = FastLanguageModel.from_pretrained(\n",
                    "        model_name=BASE_MODEL,\n",
                    "        max_seq_length=MAX_SEQ_LENGTH,\n",
                    "        dtype=None,\n",
                    "        load_in_4bit=True,\n",
                    "    )\n",
                    "    tokenizer = get_chat_template(tokenizer, chat_template='qwen-2.5')\n",
                    "    model = FastLanguageModel.get_peft_model(\n",
                    "        model,\n",
                    "        r=32,\n",
                    "        lora_alpha=64,\n",
                    "        lora_dropout=0,\n",
                    "        bias='none',\n",
                    "        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],\n",
                    "        use_gradient_checkpointing='unsloth',\n",
                    "        use_rslora=True,\n",
                    "        random_state=42,\n",
                    "    )\n",
                    "    ds = load_dataset('json', data_files={'train': f'/content/datasets/{train_fn}', 'validation': f'/content/datasets/{val_fn}'})\n",
                    "    ds = ds.map(lambda b: {'text': [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False) for m in b['messages']]}, batched=True)\n",
                    "    print(f'[{model_tag}] Train={len(ds[\"train\"])} | Val={len(ds[\"validation\"])} | bf16={is_bfloat16_supported()}', flush=True)\n",
                    "\n",
                    "    out_dir = pathlib.Path(f'/content/out_{model_tag}')\n",
                    "    if out_dir.exists():\n",
                    "        shutil.rmtree(out_dir)\n",
                    "\n",
                    "    # 3 epochs, effective batch=16 (4x4) — ~8-12 min on T4, ~3 min on L4/A100\n",
                    "    trainer = SFTTrainer(\n",
                    "        model=model,\n",
                    "        tokenizer=tokenizer,\n",
                    "        train_dataset=ds['train'],\n",
                    "        eval_dataset=ds['validation'],\n",
                    "        args=SFTConfig(\n",
                    "            output_dir=str(out_dir / 'ckpt'),\n",
                    "            dataset_text_field='text',\n",
                    "            max_seq_length=MAX_SEQ_LENGTH,\n",
                    "            packing=False,\n",
                    "            per_device_train_batch_size=4,\n",
                    "            per_device_eval_batch_size=4,\n",
                    "            gradient_accumulation_steps=4,\n",
                    "            num_train_epochs=3,\n",
                    "            learning_rate=2e-4,\n",
                    "            warmup_ratio=0.06,\n",
                    "            lr_scheduler_type='cosine',\n",
                    "            weight_decay=0.01,\n",
                    "            optim='adamw_8bit',\n",
                    "            fp16=not is_bfloat16_supported(),\n",
                    "            bf16=is_bfloat16_supported(),\n",
                    "            logging_steps=20,\n",
                    "            eval_strategy='epoch',\n",
                    "            save_strategy='no',\n",
                    "            seed=42,\n",
                    "            report_to='none',\n",
                    "        ),\n",
                    "    )\n",
                    "    trainer = train_on_responses_only(trainer, instruction_part='<|im_start|>user\\n', response_part='<|im_start|>assistant\\n')\n",
                    "    res = trainer.train()\n",
                    "    ev = trainer.evaluate()\n",
                    "    print(f'[{model_tag}] DONE train_loss={res.training_loss:.4f} | eval_loss={ev.get(\"eval_loss\", 0):.4f} | elapsed={time.time()-t_all:.0f}s', flush=True)\n",
                    "\n",
                    "    # Quick bilingual smoke test before GGUF export\n",
                    "    FastLanguageModel.for_inference(model)\n",
                    "    inp = tokenizer.apply_chat_template([{'role': 'system', 'content': smoke_sys}, {'role': 'user', 'content': smoke_q}], tokenize=True, add_generation_prompt=True, return_tensors='pt').to(model.device)\n",
                    "    gen = model.generate(input_ids=inp, max_new_tokens=160, temperature=0.3, top_p=0.9)\n",
                    "    print(f'[{model_tag}] SMOKE TEST: ' + tokenizer.decode(gen[0][inp.shape[1]:], skip_special_tokens=True).strip()[:300], flush=True)\n",
                    "\n",
                    "    # Merge LoRA into 16-bit and export BOTH Q8_0 (max fidelity) and Q4_K_M (max Maxwell speed)\n",
                    "    gguf_dir = out_dir / 'gguf'\n",
                    "    model.save_pretrained_gguf(str(gguf_dir), tokenizer, quantization_method=['q8_0', 'q4_k_m'])\n",
                    "\n",
                    "    uploaded = {}\n",
                    "    # Unsloth writes GGUFs either inside gguf_dir or current working dir / out_dir\n",
                    "    found = list(gguf_dir.glob('*.gguf')) + list(pathlib.Path('/content').glob(f'*{model_tag}*.gguf')) + list(pathlib.Path('/content').glob('*unsloth*.gguf')) + list(pathlib.Path('/content').glob('*Q8_0*.gguf')) + list(pathlib.Path('/content').glob('*Q4_K_M*.gguf'))\n",
                    "    seen = set()\n",
                    "    for g in sorted(found):\n",
                    "        if g.resolve() in seen or not g.exists():\n",
                    "            continue\n",
                    "        seen.add(g.resolve())\n",
                    "        low = g.name.lower()\n",
                    "        if 'q8_0' in low:\n",
                    "            rname = f'{model_tag}-3b-Q8_0.gguf'\n",
                    "        elif 'q4_k_m' in low:\n",
                    "            rname = f'{model_tag}-3b-Q4_K_M.gguf'\n",
                    "        else:\n",
                    "            continue\n",
                    "        if rname not in uploaded:\n",
                    "            uploaded[rname] = upload_gguf_streaming(g, rname)\n",
                    "\n",
                    "    assert len(uploaded) == 2, f'Expected Q8_0 + Q4_K_M GGUFs, got: {uploaded}'\n",
                    "\n",
                    "    # Cleanup VRAM & disk completely before next model\n",
                    "    del trainer, model, tokenizer, ds\n",
                    "    gc.collect()\n",
                    "    torch.cuda.empty_cache()\n",
                    "    shutil.rmtree(out_dir, ignore_errors=True)\n",
                    "    for stray in pathlib.Path('/content').glob('*.gguf'):\n",
                    "        stray.unlink(missing_ok=True)\n",
                    "    print(f'=== {model_tag} COMPLETE & UPLOADED IN {(time.time()-t_all)/60:.1f} MIN ===', flush=True)\n",
                    "    return uploaded\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "#@title 3. Train, Export & Upload `consumer-llm` (INEGI 9 sources + pulse-mexico + GIM Ch. 1-6)\n",
                    "res_consumer = train_export_and_upload(\n",
                    "    model_tag='consumer-llm',\n",
                    "    train_fn='consumer_llm_train_messages.jsonl',\n",
                    "    val_fn='consumer_llm_val_messages.jsonl',\n",
                    "    smoke_sys='Eres consumer-llm, experto en mercado mexicano (INEGI + pulse-mexico) e ideación (GIM 3e Cap. 1-6).',\n",
                    "    smoke_q='Resume el mercado de suministro de agua (CCIF 0441) en México según ENIGH 2024 y pulse-mexico.com, y aplica el Mapa de Atributos del Capítulo 2.',\n",
                    ")\n",
                    "print('CONSUMER_LLM_UPLOADED:', json.dumps(res_consumer, indent=2))\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "#@title 4. Train, Export & Upload `gim-llm` (Full 14-Chapter Global Innovation Management 3e EN+ES)\n",
                    "res_gim = train_export_and_upload(\n",
                    "    model_tag='gim-llm',\n",
                    "    train_fn='gim_llm_train_messages.jsonl',\n",
                    "    val_fn='gim_llm_val_messages.jsonl',\n",
                    "    smoke_sys='Eres gim-llm, experto bilingüe en Global Innovation Management 3e / Gestión Global de la Innovación 3e de J. Christopher Westland.',\n",
                    "    smoke_q='Explica el Flujo de Innovación de 5 Etapas de Westland y cómo se aplica la sustracción de características del Capítulo 2 (Sony Walkman).',\n",
                    ")\n",
                    "print('GIM_LLM_UPLOADED:', json.dumps(res_gim, indent=2))\n",
                    "print('\\nALL_FOUR_GGUFS_UPLOADED_OK')\n",
                ],
            },
        ],
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NB_OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Wrote unified Colab notebook -> {NB_OUT}")


def setup() -> None:
    token = secrets.token_hex(16)
    base_url = f"https://89.167.22.10.sslip.io/_lora_stage/{token}"

    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(HETZNER_HOST, username=HETZNER_USER, password=HETZNER_PASS, timeout=20)

    run(ssh, "mkdir -p /var/tmp/lora_stage/datasets /var/tmp/lora_stage/uploads")
    sftp = ssh.open_sftp()
    with sftp.open("/var/tmp/lora_stage/lora_stage_server.py", "w") as f:
        f.write(STAGE_SERVER_PY)
    for name, lp in DATASETS.items():
        sftp.put(str(lp), f"/var/tmp/lora_stage/datasets/{name}")
        print(f"  Uploaded dataset {name} ({lp.stat().st_size/1e6:.2f} MB)")

    unit = f"""[Unit]
Description=Temporary LoRA GGUF Colab Staging Receiver (Port 8099)
After=network.target

[Service]
Type=simple
User=root
Environment="LORA_STAGE_TOKEN={token}"
Environment="PYTHONUNBUFFERED=1"
ExecStart=/usr/bin/python3 /var/tmp/lora_stage/lora_stage_server.py
Restart=always
RestartSec=2

[Install]
WantedBy=multi-user.target
"""
    with sftp.open("/etc/systemd/system/lora-stage-tmp.service", "w") as f:
        f.write(unit)

    with sftp.open("/etc/nginx/sites-enabled/sslip-llm.conf", "r") as f:
        conf = f.read().decode("utf-8", "ignore")
    if "# BEGIN LORA_STAGE_TMP" in conf:
        a = conf.index("    # BEGIN LORA_STAGE_TMP")
        b = conf.index("# END LORA_STAGE_TMP\n") + len("# END LORA_STAGE_TMP\n")
        conf = conf[:a] + conf[b:]
    patched = conf.replace("    location /api/agents/ {", NGINX_SNIPPET + "\n    location /api/agents/ {", 1)
    assert "# BEGIN LORA_STAGE_TMP" in patched, "Failed to patch sslip-llm.conf"
    with sftp.open("/etc/nginx/sites-enabled/sslip-llm.conf", "w") as f:
        f.write(patched)
    sftp.close()

    run(ssh, "systemctl daemon-reload && systemctl restart lora-stage-tmp && nginx -t && systemctl reload nginx")
    ssh.close()

    TOKEN_FILE.write_text(json.dumps({"token": token, "base_url": base_url}, indent=2), encoding="utf-8")
    write_unified_colab_notebook(base_url)

    # Verify HTTPS reachability from outside Hetzner (just like Colab will access it)
    r = httpx.get(f"{base_url}/health", timeout=15.0)
    r.raise_for_status()
    print("Verified staging HTTPS bridge:", r.status_code, r.json())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--teardown", action="store_true")
    args = p.parse_args()
    if args.teardown:
        teardown()
    else:
        setup()
