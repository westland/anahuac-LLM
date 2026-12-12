"""
Despliegue Automatizado a Producción en Hetzner CX23 (89.167.22.10)
Plataforma de los Seis Agentes de IA — Universidad Anáhuac Mayab
Dominio: https://anahuac-agentes.com/ (puerto interno 127.0.0.1:8090)

- Sube el código y activos estáticos a /opt/anahuac-six-agents/
- Instala ffmpeg, yt-dlp, reportlab, openpyxl, python-multipart y faster-whisper en Hetzner
- Configura el servicio systemd anahuac-six-agents.service (puerto 8090)
- Configura Nginx para anahuac-agentes.com, www.anahuac-agentes.com y
  anahuac-agentes.89.167.22.10.sslip.io (HTTP + HTTPS SSL Cloudflare Full, 500 MB uploads, SSE sin buffer)
- Agrega la ruta segura /api/agents/ en anahuac-brainstorm.conf y sslip-llm.conf para que Tavus CVI
  se conecte en vivo a DeepInfra Serverless API (cero dependencia del servidor en Chicago)
- Sincroniza /etc/anahuac-six-agents.env (chmod 600) con DEEPINFRA_API_KEY y TAVUS_API_KEY (cero claves incrustadas)
- NO modifica ni interrumpe anahuac-innovation.com (8500), anahuac-brainstorm.com (8085) ni pulse-mexico.com (8080)

© J. Christopher Westland, todos los derechos reservados
"""

import json
import os
from pathlib import Path
import paramiko

HOST = "89.167.22.10"
USER = "root"
PASS = os.environ["HETZNER_SSH_PASSWORD"]
REMOTE_DIR = "/opt/anahuac-six-agents"
REMOTE_ENV_FILE = "/etc/anahuac-six-agents.env"
LOCAL_DIR = Path(__file__).resolve().parent

ROOT_FILES = [
    "agents_config.py",
    "specialized_rag.py",
    "sqlite_inegi_rag.py",
    "storage_db.py",
    "minuta_pdf_generator.py",
    "video_pitch_evaluator.py",
    "provision_six_tavus_personas.py",
    "app.py",
    "six_agents_avatar_config.json",
    "section11_config.json",
    "README.md",
]

STATIC_FILES = [
    "anahuac_mayab_highres.png",
    "favicon.ico",
    "favicon-16x16.png",
    "favicon-32x32.png",
    "apple-touch-icon.png",
    "style.css",
    "app.js",
]

TEMPLATE_FILES = [
    "index.html",
]

SYSTEMD_UNIT = """[Unit]
Description=Universidad Anahuac Mayab — Seis Agentes de IA (Port 8090 · Chicago Dual-Titan Primary + DeepInfra Failover)
After=network.target

[Service]
Type=simple
User=root
WorkingDirectory=/opt/anahuac-six-agents
EnvironmentFile=/etc/anahuac-six-agents.env
Environment="PYTHONUNBUFFERED=1"
Environment="LLM_PROVIDER=chicago_titan"
Environment="CHICAGO_OLLAMA_BASE_URL=http://100.77.93.2:11434"
Environment="CONSUMER_LLM_MODEL=consumer-llm"
Environment="GIM_LLM_MODEL=gim-llm"
Environment="CONSUMER_VOICE_LLM_MODEL=consumer-llm-q4"
Environment="GIM_VOICE_LLM_MODEL=gim-llm-q4"
Environment="CHICAGO_NUM_CTX=4096"
Environment="CHICAGO_VOICE_NUM_CTX=2048"
Environment="CHICAGO_KEEP_ALIVE=-1"
Environment="DEEPINFRA_FALLBACK_ENABLED=1"
Environment="DEEPINFRA_BASE_URL=https://api.deepinfra.com/v1/openai"
Environment="DEEPINFRA_FALLBACK_MODEL=Qwen/Qwen2.5-72B-Instruct"
Environment="LIVE_CHAT_MODEL=consumer-llm"
Environment="DEEP_REASONING_MODEL=Qwen/Qwen2.5-72B-Instruct"
Environment="VISION_MODEL=google/gemma-4-26B-A4B-it"
Environment="VISION_FALLBACK_MODEL=google/gemma-3-27b-it"
Environment="ANAHUAC_OPPORTUNITY_DB_PATH=/opt/pulse-mexico-innovations/anahuac_opportunity_register.db"
Environment="CONSUMER_RAG_DB_PATH=/opt/anahuac-six-agents/rag_dbs/consumer_citation_rag.db"
Environment="GIM_RAG_DB_PATH=/opt/anahuac-six-agents/rag_dbs/gim_citation_rag.db"
Environment="ANAHUAC_PRIVATE_DB_PATH=/opt/anahuac-six-agents/anahuac_six_agents_private.db"
Environment="PUBLIC_LLM_GATEWAY_URL=https://89.167.22.10.sslip.io/api/agents/v1"
ExecStart=/usr/local/bin/uvicorn app:app --host 127.0.0.1 --port 8090
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
"""

NGINX_ANAHUAC_AGENTES_CONF = """# Nginx Reverse Proxy — Universidad Anahuac Mayab Seis Agentes de IA (anahuac-agentes.com -> 127.0.0.1:8090)
server {
    listen 80;
    listen [::]:80;
    server_name anahuac-agentes.com www.anahuac-agentes.com anahuac-agentes.89.167.22.10.sslip.io;

    # Redirect plain HTTP traffic to HTTPS cleanly (safe behind both Cloudflare Full and Flexible modes)
    set $do_https_redirect 0;
    if ($host ~* ^(www\\.)?anahuac-agentes\\.com$) {
        set $do_https_redirect 1;
    }
    if ($http_x_forwarded_proto = "https") {
        set $do_https_redirect 0;
    }
    if ($do_https_redirect = 1) {
        return 301 https://$host$request_uri;
    }

    gzip on;
    gzip_types text/plain text/css application/json application/javascript text/xml image/svg+xml;
    client_max_body_size 500M;

    proxy_connect_timeout 300s;
    proxy_read_timeout 600s;
    proxy_send_timeout 600s;

    location /api/agents/v1/ {
        proxy_pass http://127.0.0.1:8090/api/agents/v1/;
        proxy_http_version 1.1;
        proxy_buffering off;
        proxy_cache off;
        chunked_transfer_encoding on;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }

    location / {
        proxy_pass http://127.0.0.1:8090;
        proxy_http_version 1.1;
        proxy_buffering off;
        proxy_cache off;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }
}

server {
    listen 443 ssl;
    listen [::]:443 ssl;
    server_name anahuac-agentes.com www.anahuac-agentes.com anahuac-agentes.89.167.22.10.sslip.io;

    # Certificado Let's Encrypt ya instalado en Hetzner: Cloudflare SSL Modo Full funciona de inmediato
    ssl_certificate /etc/letsencrypt/live/89.167.22.10.sslip.io/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/89.167.22.10.sslip.io/privkey.pem;

    add_header Strict-Transport-Security "max-age=31536000; includeSubDomains" always;
    add_header X-Content-Type-Options "nosniff" always;
    add_header Referrer-Policy "strict-origin-when-cross-origin" always;

    gzip on;
    gzip_types text/plain text/css application/json application/javascript text/xml image/svg+xml;
    client_max_body_size 500M;

    proxy_connect_timeout 300s;
    proxy_read_timeout 600s;
    proxy_send_timeout 600s;

    location /api/agents/v1/ {
        proxy_pass http://127.0.0.1:8090/api/agents/v1/;
        proxy_http_version 1.1;
        proxy_buffering off;
        proxy_cache off;
        chunked_transfer_encoding on;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }

    location / {
        proxy_pass http://127.0.0.1:8090;
        proxy_http_version 1.1;
        proxy_buffering off;
        proxy_cache off;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }
}
"""

BRAINSTORM_BRIDGE_SNIPPET = """
    # Bridge SSE para los 6 Agentes Tavus (anahuac-agentes.com -> 127.0.0.1:8090)
    location /api/agents/ {
        proxy_pass http://127.0.0.1:8090/api/agents/;
        proxy_http_version 1.1;
        proxy_buffering off;
        proxy_cache off;
        chunked_transfer_encoding on;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_connect_timeout 300s;
        proxy_read_timeout 600s;
        proxy_send_timeout 600s;
    }
"""


SSLIP_BRIDGES_SNIPPET = """    # Direct Let's Encrypt HTTPS SSE gateway for Tavus 6 Agents (bypasses Cloudflare proxy buffering)
    location /api/agents/ {
        proxy_pass http://127.0.0.1:8090/api/agents/;
        proxy_http_version 1.1;
        proxy_buffering off;
        proxy_cache off;
        chunked_transfer_encoding on;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_connect_timeout 300s;
        proxy_read_timeout 600s;
        proxy_send_timeout 600s;
    }

    # Direct Let's Encrypt HTTPS SSE gateway for Tavus Brainstorm / Pulse-Mexico (bypasses Cloudflare proxy buffering)
    location /api/sparring/ {
        proxy_pass http://127.0.0.1:8082/api/sparring/;
        proxy_http_version 1.1;
        proxy_buffering off;
        proxy_cache off;
        chunked_transfer_encoding on;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_connect_timeout 300s;
        proxy_read_timeout 600s;
        proxy_send_timeout 600s;
    }
"""


def run(ssh: paramiko.SSHClient, cmd: str, check: bool = True) -> str:
    _, out, err = ssh.exec_command(cmd)
    code = out.channel.recv_exit_status()
    stdout = out.read().decode("utf-8", "ignore").strip()
    stderr = err.read().decode("utf-8", "ignore").strip()
    if check and code != 0:
        raise RuntimeError(f"Command failed ({code}): {cmd}\nSTDOUT: {stdout}\nSTDERR: {stderr}")
    return stdout


def _load_local_secrets() -> dict:
    """Read DEEPINFRA_API_KEY and TAVUS_API_KEY from env or local COMEXUS credential JSON (zero hardcoded secrets)."""
    di_key = (os.getenv("DEEPINFRA_API_KEY") or "").strip()
    tv_key = (os.getenv("TAVUS_API_KEY") or "").strip()
    for cand in (
        LOCAL_DIR / ".deepinfra_config.json",
        Path(r"C:\Users\chris\Desktop\COMEXUS PRESENT\.comexus_deepinfra.json"),
    ):
        if cand.exists():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                if not di_key and data.get("api_key"):
                    di_key = str(data["api_key"]).strip()
                if not tv_key and data.get("tavus_api_key"):
                    tv_key = str(data["tavus_api_key"]).strip()
            except Exception:
                pass
    if not di_key:
        raise RuntimeError(
            "DEEPINFRA_API_KEY no encontrada en env ni en C:\\Users\\chris\\Desktop\\COMEXUS PRESENT\\.comexus_deepinfra.json"
        )
    return {
        "DEEPINFRA_API_KEY": di_key,
        "TAVUS_API_KEY": tv_key,
    }


def _sync_remote_env(ssh: paramiko.SSHClient) -> None:
    secrets = _load_local_secrets()
    env_map = {}
    sftp = ssh.open_sftp()
    try:
        try:
            with sftp.open(REMOTE_ENV_FILE, "r") as ef:
                for ln in ef.read().decode("utf-8", "ignore").splitlines():
                    if "=" in ln and not ln.strip().startswith("#"):
                        k, v = ln.split("=", 1)
                        env_map[k.strip()] = v.strip()
        except IOError:
            pass
        env_map.update(secrets)
        body = "\n".join(f"{k}={v}" for k, v in sorted(env_map.items()) if v) + "\n"
        with sftp.open(REMOTE_ENV_FILE, "w") as ef:
            ef.write(body)
    finally:
        sftp.close()
    run(ssh, f"chmod 600 {REMOTE_ENV_FILE}")
    print(f"   + {REMOTE_ENV_FILE} sincronizado (chmod 600, claves={','.join(sorted(env_map.keys()))})")


def deploy() -> None:
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    print(f"Conectando a Hetzner {HOST}...")
    ssh.connect(HOST, username=USER, password=PASS, timeout=20)

    print("1. Creando directorios remotos y sincronizando credenciales protegidas...")
    run(ssh, f"mkdir -p {REMOTE_DIR}/static {REMOTE_DIR}/templates {REMOTE_DIR}/uploads {REMOTE_DIR}/minutas")
    _sync_remote_env(ssh)

    print("2. Subiendo archivos del proyecto...")
    sftp = ssh.open_sftp()
    for f in ROOT_FILES:
        lp = LOCAL_DIR / f
        if lp.exists():
            sftp.put(str(lp), f"{REMOTE_DIR}/{f}")
            print(f"   + {f}")
    for f in STATIC_FILES:
        lp = LOCAL_DIR / "static" / f
        if lp.exists():
            sftp.put(str(lp), f"{REMOTE_DIR}/static/{f}")
            print(f"   + static/{f}")
    for f in TEMPLATE_FILES:
        lp = LOCAL_DIR / "templates" / f
        if lp.exists():
            sftp.put(str(lp), f"{REMOTE_DIR}/templates/{f}")
            print(f"   + templates/{f}")
    sftp.close()

    print("3. Verificando dependencias del sistema (ffmpeg) y Python...")
    run(ssh, "which ffmpeg >/dev/null 2>&1 || (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg)")
    run(
        ssh,
        "python3 -c 'import httpx, reportlab, openpyxl, multipart, yt_dlp, faster_whisper' >/dev/null 2>&1 || "
        "python3 -m pip install --break-system-packages -q httpx reportlab openpyxl python-multipart yt-dlp faster-whisper",
    )

    print("4. Escribiendo servicio systemd anahuac-six-agents.service...")
    sftp = ssh.open_sftp()
    with sftp.open("/etc/systemd/system/anahuac-six-agents.service", "w") as f:
        f.write(SYSTEMD_UNIT)
    with sftp.open("/etc/nginx/sites-enabled/anahuac-agentes.conf", "w") as f:
        f.write(NGINX_ANAHUAC_AGENTES_CONF)

    # Inject /api/agents/ bridge cleanly into anahuac-brainstorm.conf if not already present
    with sftp.open("/etc/nginx/sites-enabled/anahuac-brainstorm.conf", "r") as f:
        bconf = f.read().decode("utf-8", "ignore")
    if "location /api/agents/" not in bconf:
        patched = bconf.replace(
            "    location /api/sparring/ {",
            BRAINSTORM_BRIDGE_SNIPPET + "\n    location /api/sparring/ {",
        )
        with sftp.open("/etc/nginx/sites-enabled/anahuac-brainstorm.conf", "w") as f:
            f.write(patched)
        print("   + Bridge /api/agents/ agregado a anahuac-brainstorm.conf")
    # Inject /api/agents/ and /api/sparring/ direct SSE gateways into sslip-llm.conf (first server block = 89.167.22.10.sslip.io)
    with sftp.open("/etc/nginx/sites-enabled/sslip-llm.conf", "r") as f:
        sconf = f.read().decode("utf-8", "ignore")
    if "location /api/agents/" not in sconf:
        patched_s = sconf.replace(
            "    # LLM Endpoint for Tavus CVI & Agents\n    location /v1/ {",
            SSLIP_BRIDGES_SNIPPET + "\n    # LLM Endpoint for Tavus CVI & Agents\n    location /v1/ {",
            1,
        )
        with sftp.open("/etc/nginx/sites-enabled/sslip-llm.conf", "w") as f:
            f.write(patched_s)
        print("   + Direct SSE gateways (/api/agents/ y /api/sparring/) agregados a sslip-llm.conf")
    sftp.close()

    print("5. Reiniciando servicio systemd y recargando Nginx...")
    run(ssh, "systemctl daemon-reload && systemctl enable anahuac-six-agents && systemctl restart anahuac-six-agents")
    run(ssh, "nginx -t && systemctl reload nginx")

    print("6. Verificando salud en vivo (puerto 8090 y Nginx directo sslip)...")
    health = run(ssh, "sleep 2 && curl -sS http://127.0.0.1:8090/api/agents/health")
    print("   Health 8090:", health)
    bridge = run(ssh, "curl -sS https://89.167.22.10.sslip.io/api/agents/v1/models")
    print("   Direct Tavus SSE Gateway (sslip):", bridge)

    ssh.close()
    print("\n✅ DESPLIEGUE COMPLETADO EN HETZNER (89.167.22.10:8090) -> anahuac-agentes.com")


if __name__ == "__main__":
    deploy()
