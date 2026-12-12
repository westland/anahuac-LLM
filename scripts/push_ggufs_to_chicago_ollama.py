#!/usr/bin/env python3
"""
Push trained merged LoRA GGUF files from Hetzner staging (`/var/tmp/lora_stage/uploads/`)
directly into the Chicago Dual-Titan Ollama server (`http://100.77.93.2:11434`) over
Tailscale via Ollama's HTTP `/api/blobs` + `/api/create` API (zero SSH on Chicago needed!).

Benchmarks BOTH `Q8_0` (3.25 GB, highest LoRA accuracy) and `Q4_K_M` (1.93 GB, fastest
Maxwell throughput) live on Chicago, and binds production aliases `consumer-llm` and
`gim-llm` to the selected quantization.
"""

from __future__ import annotations

import argparse
import json
import os
import paramiko

HETZNER_HOST = "89.167.22.10"
HETZNER_USER = "root"
HETZNER_PASS = os.environ["HETZNER_SSH_PASSWORD"]

REMOTE_PUSHER_PY = r'''#!/usr/bin/env python3
"""Run on Hetzner: stream GGUF blobs from /var/tmp/lora_stage/uploads/ -> Chicago Ollama 100.77.93.2:11434."""
import hashlib
import http.client
import json
import pathlib
import sys
import time
import urllib.parse
import httpx

CHICAGO = "http://100.77.93.2:11434"
UP_DIR = pathlib.Path("/var/tmp/lora_stage/uploads")

QWEN25_TEMPLATE = """{{- if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{- end }}
{{- range .Messages }}
{{- if eq .Role "user" }}<|im_start|>user
{{ .Content }}<|im_end|>
{{- else if eq .Role "assistant" }}<|im_start|>assistant
{{ .Content }}<|im_end|>
{{- end }}
{{- end }}<|im_start|>assistant
"""

SYSTEMS = {
    "consumer-llm": (
        "Eres consumer-llm, especialista bilingüe en mercado mexicano (9 bases INEGI "
        "2024-2026: ENIGH, ENG, CE, DENUE, EMEC, IMCP, ENDUTIH, ENCO, INPC; "
        "pulse-mexico.com) e ideación (Gestión Global de la Innovación 3e, Cap. 1-6). "
        "Organiza por CCIF/SCIAN, cita fuente y año exactos y jamás inventes cifras."
    ),
    "gim-llm": (
        "Eres gim-llm, especialista bilingüe en Gestión Global de la Innovación "
        "(Global Innovation Management 3e, J. Christopher Westland, Cap. 1-14): "
        "Flujo de 5 Etapas, Mapas de Atributos, Caja Morfológica, Plataformas, "
        "Cadenas de Consumo, Estrategias de Entrada, PI y Empresa Agéntica. "
        "Cita capítulo y página del contexto y jamás inventes datos."
    ),
}


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def upload_blob_streaming(p: pathlib.Path) -> str:
    digest = "sha256:" + sha256_file(p)
    sz = p.stat().st_size
    r = httpx.head(f"{CHICAGO}/api/blobs/{digest}", timeout=10.0)
    if r.status_code == 200:
        print(f"  [BLOB EXISTS] {p.name} -> {digest[:24]}... ({sz/1e9:.2f} GB)", flush=True)
        return digest

    print(f"  [UPLOADING BLOB] {p.name} ({sz/1e9:.2f} GB) -> {CHICAGO}/api/blobs/{digest[:24]}...", flush=True)
    t0 = time.time()
    parsed = urllib.parse.urlparse(CHICAGO)
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port or 11434, timeout=1800)
    conn.putrequest("POST", f"/api/blobs/{digest}")
    conn.putheader("Content-Length", str(sz))
    conn.putheader("Content-Type", "application/octet-stream")
    conn.endheaders()
    sent = 0
    last_pct = -10
    with p.open("rb") as f:
        while True:
            buf = f.read(2 * 1024 * 1024)
            if not buf:
                break
            conn.send(buf)
            sent += len(buf)
            pct = int(100 * sent / sz)
            if pct >= last_pct + 20:
                print(f"    {pct}% ({sent/1e9:.2f}/{sz/1e9:.2f} GB, {time.time()-t0:.0f}s)", flush=True)
                last_pct = pct
    resp = conn.getresponse()
    body = resp.read().decode("utf-8", "ignore")
    conn.close()
    if resp.status not in (200, 201):
        raise RuntimeError(f"Blob upload failed HTTP {resp.status}: {body[:300]}")
    print(f"  [BLOB OK] {p.name} uploaded in {time.time()-t0:.1f}s!", flush=True)
    return digest


def create_ollama_from_blob(model_name: str, gguf_filename: str, digest: str, family_key: str) -> None:
    payload = {
        "model": model_name,
        "files": {gguf_filename: digest},
        "template": QWEN25_TEMPLATE,
        "system": SYSTEMS[family_key],
        "parameters": {
            "num_ctx": 4096,
            "temperature": 0.30,
            "top_p": 0.90,
            "repeat_penalty": 1.08,
            "stop": ["<|im_start|>", "<|im_end|>", "<|endoftext|>"],
        },
        "stream": True,
    }
    print(f"  [CREATE] {model_name} <- {gguf_filename} ({digest[:24]}...)", flush=True)
    with httpx.Client() as c:
        with c.stream("POST", f"{CHICAGO}/api/create", json=payload, timeout=300.0) as r:
            r.raise_for_status()
            for ln in r.iter_lines():
                if not ln:
                    continue
                d = json.loads(ln)
                if d.get("error"):
                    raise RuntimeError(f"Create {model_name} failed: {d['error']}")
                st = d.get("status", "")
                if st in ("success", "writing manifest"):
                    print(f"    [{model_name}] {st}", flush=True)


def bench_model(model_name: str, prompt: str) -> dict:
    with httpx.Client() as c:
        # Warm load + 2nd turn cached TTFT
        for i in range(2):
            t0 = time.time()
            ttft = None
            chunks = []
            stats = {}
            with c.stream(
                "POST",
                f"{CHICAGO}/api/chat",
                json={
                    "model": model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": True,
                    "keep_alive": "10m",
                    "options": {"num_ctx": 4096, "num_predict": 80, "temperature": 0.3},
                },
                timeout=120.0,
            ) as r:
                r.raise_for_status()
                for ln in r.iter_lines():
                    if not ln:
                        continue
                    d = json.loads(ln)
                    tok = (d.get("message") or {}).get("content") or ""
                    if tok:
                        if ttft is None:
                            ttft = time.time() - t0
                        chunks.append(tok)
                    if d.get("done"):
                        stats = d
            if i == 1:
                ev = stats.get("eval_count", len(chunks))
                ed = (stats.get("eval_duration") or 1) / 1e9
                pe = (stats.get("prompt_eval_duration") or 0) / 1e9
                return {
                    "model": model_name,
                    "warm_ttft_s": round(ttft or 0.0, 2),
                    "prompt_eval_s": round(pe, 2),
                    "tok_per_s": round(ev / ed, 2) if ed > 0 else 0.0,
                    "total_s": round(time.time() - t0, 2),
                    "sample": "".join(chunks).strip()[:220],
                }
    return {}


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "push_and_bench"
    files = {
        "consumer-llm-q8": ("consumer-llm-3b-Q8_0.gguf", "consumer-llm"),
        "consumer-llm-q4": ("consumer-llm-3b-Q4_K_M.gguf", "consumer-llm"),
        "gim-llm-q8": ("gim-llm-3b-Q8_0.gguf", "gim-llm"),
        "gim-llm-q4": ("gim-llm-3b-Q4_K_M.gguf", "gim-llm"),
    }

    if mode == "promote":
        # Usage: promote q8|q4
        quant = sys.argv[2]
        assert quant in ("q8", "q4")
        q_suf = "Q8_0" if quant == "q8" else "Q4_K_M"
        for fam in ("consumer-llm", "gim-llm"):
            fn = f"{fam}-3b-{q_suf}.gguf"
            p = UP_DIR / fn
            digest = "sha256:" + sha256_file(p)
            create_ollama_from_blob(fam, fn, digest, fam)
        # Unload non-prod runners and pin live models cleanly
        with httpx.Client() as c:
            for m in ("consumer-llm-q8", "consumer-llm-q4", "gim-llm-q8", "gim-llm-q4", "qwen2.5:3b"):
                try:
                    c.post(f"{CHICAGO}/api/generate", json={"model": m, "keep_alive": 0}, timeout=10.0)
                except Exception:
                    pass
            for fam in ("consumer-llm", "gim-llm"):
                c.post(f"{CHICAGO}/api/chat", json={"model": fam, "messages": [{"role": "user", "content": "ok"}], "stream": False, "keep_alive": -1, "options": {"num_ctx": 4096, "num_predict": 1}}, timeout=45.0)
            print("\nActive /api/ps after promotion:", json.dumps(c.get(f"{CHICAGO}/api/ps", timeout=10.0).json(), indent=2), flush=True)
        return

    digests = {}
    for mname, (fn, fam) in files.items():
        p = UP_DIR / fn
        if not p.exists():
            print(f"  [SKIP] {fn} not yet present on Hetzner", flush=True)
            continue
        dig = upload_blob_streaming(p)
        digests[mname] = dig
        create_ollama_from_blob(mname, fn, dig, fam)

    print("\n=== BENCHMARKING TRAINED LORA GGUFS ON CHICAGO DUAL-TITAN ===", flush=True)
    for mname, (_, fam) in files.items():
        if mname not in digests:
            continue
        q = (
            "En 2 oraciones, ¿cuál es el tamaño del mercado de suministro de agua (CCIF 0441) en ENIGH 2024 y qué dolores reporta pulse-mexico.com?"
            if fam == "consumer-llm"
            else "En 2 oraciones, explica el Flujo de Innovación de 5 Etapas y la sustracción de características del Capítulo 2 de Westland."
        )
        res = bench_model(mname, q)
        print(" ", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--promote", choices=["q8", "q4"], default=None)
    args = p.parse_args()

    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(HETZNER_HOST, username=HETZNER_USER, password=HETZNER_PASS, timeout=20)
    sftp = ssh.open_sftp()
    with sftp.open("/var/tmp/lora_stage/push_to_chicago.py", "w") as f:
        f.write(REMOTE_PUSHER_PY)
    sftp.close()

    cmd = (
        f"python3 -u /var/tmp/lora_stage/push_to_chicago.py promote {args.promote}"
        if args.promote
        else "python3 -u /var/tmp/lora_stage/push_to_chicago.py push_and_bench"
    )
    _, out, err = ssh.exec_command(cmd)
    for line in iter(out.readline, ""):
        print(line, end="", flush=True)
    code = out.channel.recv_exit_status()
    se = err.read().decode("utf-8", "ignore").strip()
    ssh.close()
    if code != 0:
        raise RuntimeError(f"Remote pusher failed ({code}): {se}")


if __name__ == "__main__":
    main()
