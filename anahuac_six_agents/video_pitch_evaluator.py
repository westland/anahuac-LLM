"""
Motor de Evaluación de Videopitch Fase 2 — León (2.º Semestre) y Alex (4.º Semestre)
Universidad Anáhuac Mayab · UChallenge XVIII · Ciclo 202710

Cumple estrictamente la Sección 8 y Sección 11 de Especificacion_seis_agentes_IA_v1.1.docx:
- Admite archivos MP4 (individual o ZIP por lote) + enlaces de YouTube, Google Drive y OneDrive.
- Verificación técnica (abre, audio válido, duración máx. 5 min; >5 min se evalúa Y se marca «Excede 5 min»;
  sin audio/dañado NO se califica y se marca «Problema técnico»).
- Transcripción de audio completa con marcas de tiempo MM:SS (faster-whisper) + inspección visual de
  fotogramas clave con Gemma 4 Vision (google/gemma-4-26B-A4B-it en DeepInfra Serverless).
- Doble evaluación independiente con los criterios en orden distinto (Qwen/Qwen2.5-72B-Instruct en DeepInfra Serverless);
  si algún criterio difiere >= 2 puntos, ejecuta automáticamente 3.ª evaluación y toma la mediana.
- Regla estricta de anclaje 1–5: ninguna calificación 4 o 5 sin evidencia observable + minuto MM:SS.
- Retroalimentación constructiva para el equipo <= 5 líneas (fortalezas primero + 2 mejoras principales).
- Propuesta Top 80 por semestre con desempates oficiales (Sec. 8.4), Zona de Revisión #71–90,
  muestra de auditoría al azar 10 %, reporte de confiabilidad y exportación Excel (.xlsx) / CSV.
- Calibración contra puntajes humanos (Sec. 8.5: >=80 % coincidencia en ±1 punto por criterio).

© J. Christopher Westland, todos los derechos reservados
"""

import base64
import csv
import io
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import tempfile
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agents_config import (
    ANCHOR_SCALE_1_5,
    BASE_DIR,
    COPYRIGHT_TEXT,
    DEEP_REASONING_MODEL,
    LIVE_CHAT_MODEL,
    VISION_FALLBACK_MODEL,
    VISION_MODEL,
    deepinfra_chat_sync,
    detect_and_redact_pii,
    get_fase2_rubric,
    llm_chat_sync,
)

MAX_DURATION_SEC = 300.0  # 5 minutos oficiales (Sec. 11)
_WHISPER_MODEL = None


def _fmt_mmss(sec: float) -> str:
    s = max(0, int(round(sec)))
    return f"{s // 60:02d}:{s % 60:02d}"


def _detect_source_type(url_or_path: str) -> str:
    low = (url_or_path or "").lower()
    if "youtube.com" in low or "youtu.be" in low:
        return "youtube"
    if "drive.google.com" in low or "docs.google.com" in low:
        return "gdrive"
    if "onedrive.live.com" in low or "1drv.ms" in low or "sharepoint.com" in low:
        return "onedrive"
    if low.startswith("http://") or low.startswith("https://"):
        return "url"
    return "mp4"


def _normalize_cloud_url(url: str, source_type: str) -> str:
    u = (url or "").strip()
    if source_type == "gdrive":
        m = re.search(r"/file/d/([A-Za-z0-9_-]+)", u) or re.search(r"[?&]id=([A-Za-z0-9_-]+)", u)
        if m:
            return f"https://drive.google.com/uc?export=download&id={m.group(1)}"
    elif source_type == "onedrive":
        if "download=1" not in u and "1drv.ms" not in u:
            sep = "&" if "?" in u else "?"
            return f"{u}{sep}download=1"
    return u


def download_video_from_url(url: str, dest_dir: Path) -> Tuple[Optional[Path], str, Optional[str]]:
    """Descarga un video desde YouTube, Google Drive, OneDrive o URL directa MP4."""
    src_type = _detect_source_type(url)
    norm_url = _normalize_cloud_url(url, src_type)
    out_tpl = str(dest_dir / "video.%(ext)s")

    # 1. Intentar yt-dlp (soporta YouTube, Google Drive, OneDrive y enlaces directos)
    yt_dlp = shutil.which("yt-dlp")
    if yt_dlp:
        cmd = [
            yt_dlp,
            "--no-playlist",
            "-f",
            "bestvideo[height<=480][ext=mp4]+bestaudio[ext=m4a]/best[height<=480][ext=mp4]/best[ext=mp4]/best",
            "--merge-output-format",
            "mp4",
            "-o",
            out_tpl,
            norm_url,
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
            if proc.returncode == 0:
                files = sorted(dest_dir.glob("video.*"))
                if files and files[0].stat().st_size > 10_000:
                    return files[0], src_type, None
        except Exception:
            pass

    # 2. Fallback directo HTTP para Google Drive / OneDrive / enlace directo .mp4
    if src_type in ("gdrive", "onedrive", "url"):
        target = dest_dir / "video.mp4"
        try:
            req = urllib.request.Request(norm_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(target, "wb") as out_f:
                shutil.copyfileobj(resp, out_f)
            if target.exists() and target.stat().st_size > 10_000:
                # Verify not an HTML error/login page
                head = target.read_bytes()[:256].lower()
                if b"<html" not in head and b"<!doctype" not in head:
                    return target, src_type, None
        except Exception as exc:
            return None, src_type, f"No se pudo descargar el enlace ({src_type}): {exc}"

    return None, src_type, f"No se pudo abrir ni descargar el video desde {src_type}. Verifica que el enlace sea público o sube el archivo MP4."


def probe_video_technical(video_path: Path) -> Dict[str, Any]:
    """Verificación técnica con ffprobe: apertura, stream de video, stream de audio y duración."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return {"ok": False, "error": "ffprobe no instalado en el servidor", "duration_sec": 0.0, "has_audio": False, "has_video": False}
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_format",
                "-show_streams",
                "-of",
                "json",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode != 0:
            return {"ok": False, "error": "El archivo de video está corrupto o no abre.", "duration_sec": 0.0, "has_audio": False, "has_video": False}
        info = json.loads(proc.stdout or "{}")
        streams = info.get("streams") or []
        has_video = any(s.get("codec_type") == "video" for s in streams)
        has_audio = any(s.get("codec_type") == "audio" for s in streams)
        dur = float((info.get("format") or {}).get("duration") or 0.0)
        if not has_audio or dur < 5.0:
            reason = "Video sin pista de audio." if not has_audio else f"Video incompleto ({dur:.1f}s)."
            return {"ok": False, "error": reason, "duration_sec": dur, "has_audio": has_audio, "has_video": has_video}
        return {"ok": True, "error": None, "duration_sec": dur, "has_audio": has_audio, "has_video": has_video}
    except Exception as exc:
        return {"ok": False, "error": f"Error técnico al inspeccionar el video: {exc}", "duration_sec": 0.0, "has_audio": False, "has_video": False}


def transcribe_video_audio(video_path: Path, work_dir: Path) -> Tuple[List[Dict[str, Any]], bool]:
    """Extrae audio WAV 16kHz y transcribe en español con marcas MM:SS (faster-whisper)."""
    global _WHISPER_MODEL
    wav_path = work_dir / "audio.wav"
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return [], False
    try:
        proc = subprocess.run(
            [ffmpeg, "-y", "-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000", str(wav_path)],
            capture_output=True,
            timeout=90,
        )
        if proc.returncode != 0 or not wav_path.exists():
            return [], False
    except Exception:
        return [], False

    segments_out: List[Dict[str, Any]] = []
    pii_found_any = False
    try:
        from faster_whisper import WhisperModel

        if _WHISPER_MODEL is None:
            _WHISPER_MODEL = WhisperModel("base", device="cpu", compute_type="int8")
        segs, _ = _WHISPER_MODEL.transcribe(str(wav_path), language="es", vad_filter=True)
        for s in segs:
            raw_txt = (s.text or "").strip()
            if not raw_txt:
                continue
            clean_txt, pii_hits = detect_and_redact_pii(raw_txt)
            if pii_hits:
                pii_found_any = True
            segments_out.append(
                {
                    "start": round(float(s.start), 1),
                    "end": round(float(s.end), 1),
                    "mmss": _fmt_mmss(float(s.start)),
                    "text": clean_txt,
                }
            )
    except Exception:
        return [], False
    return segments_out, pii_found_any


def inspect_video_keyframes(video_path: Path, duration_sec: float, work_dir: Path) -> Tuple[str, bool]:
    """Extrae hasta 6 fotogramas clave espaciados y los analiza con Gemma 4 Vision en DeepInfra Serverless."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or duration_sec < 5:
        return "Inspección visual no disponible.", False

    n_frames = min(6, max(3, int(duration_sec // 45) + 2))
    timestamps = [round(duration_sec * (i + 0.5) / n_frames, 1) for i in range(n_frames)]
    b64_frames: List[Tuple[str, str]] = []

    for idx, ts in enumerate(timestamps):
        jpg = work_dir / f"frame_{idx}.jpg"
        try:
            subprocess.run(
                [ffmpeg, "-y", "-ss", str(ts), "-i", str(video_path), "-frames:v", "1", "-vf", "scale=640:-1", "-q:v", "5", str(jpg)],
                capture_output=True,
                timeout=20,
            )
            if jpg.exists() and jpg.stat().st_size > 1000:
                b64_frames.append((_fmt_mmss(ts), base64.b64encode(jpg.read_bytes()).decode("ascii")))
        except Exception:
            continue

    if not b64_frames:
        return "No se pudieron extraer fotogramas del video.", False

    ts_list_str = ", ".join(t for t, _ in b64_frames)
    prompt = (
        f"Observa estos {len(b64_frames)} fotogramas de un videopitch universitario tomados en los minutos: {ts_list_str}.\n"
        "Describe en español de forma objetiva, breve y neutral (sin calificar producción, acento ni apariencia física):\n"
        "1. Qué se muestra en cada minuto (diapositivas, prototipo físico/digital, demostración en uso real, gráficas, pruebas con usuarios).\n"
        "2. Si el prototipo se muestra funcionando en vivo o solo son pantallas/bocetos estáticos.\n"
        "3. Si aparecen DATOS PERSONALES VISIBLES de terceros (teléfonos, correos personales, rostros identificables de entrevistados con nombre completo) — responde explícitamente «PII_VISIBLE: SÍ» o «PII_VISIBLE: NO».\n"
        "4. Si aparece contenido inapropiado u ofensivo."
    )

    content_parts: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
    for _, b64 in b64_frames:
        content_parts.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            }
        )

    for vmodel in (VISION_MODEL, VISION_FALLBACK_MODEL):
        try:
            txt = deepinfra_chat_sync(
                messages=[{"role": "user", "content": content_parts}],
                model=vmodel,
                max_tokens=600,
                temperature=0.1,
                timeout=90,
            )
            if txt:
                pii_vis = "pii_visible: sí" in txt.lower() or "pii_visible: si" in txt.lower()
                clean_txt, pii_hits = detect_and_redact_pii(txt)
                return clean_txt, (pii_vis or bool(pii_hits))
        except Exception:
            continue

    return f"Se extrajeron {len(b64_frames)} fotogramas ({ts_list_str}), pero el modelo visual de DeepInfra estuvo temporalmente ocupado.", False


def _run_single_rubric_pass(
    *,
    agent_name: str,
    semester: int,
    category: str,
    rubric_ordered: List[Dict[str, Any]],
    transcript_text: str,
    visual_notes: str,
    duration_sec: float,
    pass_label: str,
) -> Dict[str, Any]:
    """Ejecuta UNA evaluación independiente completa con la escala de anclaje 1–5."""
    rubric_lines = "\n".join(
        f"- ID {c['id']} (Peso {c['weight']}%): {c['question']}" for c in rubric_ordered
    )
    scale_lines = "\n".join(
        f"  {k} · {v['label']}: {v['descriptor']} (Ej. prototipo: {v['ejemplo_prototipo']})"
        for k, v in ANCHOR_SCALE_1_5.items()
    )

    sys_prompt = (
        f"Eres {agent_name}, evaluador(a) oficial del UChallenge XVIII (Universidad Anáhuac Mayab, {semester}.º semestre, categoría {category}).\n"
        f"Esta es la {pass_label} (totalmente independiente).\n"
        "REGLAS ESTRICTAS (Sección 8):\n"
        "1. Evalúa EXCLUSIVAMENTE lo observable en la transcripción con minutos MM:SS y las notas visuales.\n"
        "2. SIN SESGOS: ignora acento, género, apariencia, carrera, número de integrantes, música o presupuesto de edición.\n"
        "3. ESCALA DE ANCLAJE 1–5 OBLIGATORIA:\n"
        f"{scale_lines}\n"
        "4. REGLA DE EVIDENCIA: NINGÚN criterio puede recibir 4 o 5 sin evidencia observable concreta Y el minuto exacto (MM:SS) donde aparece. Si no aparece en el video, la calificación es 1.\n"
        "5. Revisa casos especiales (Sec. 8.8): si la categoría no corresponde (p. ej. Innovación sin componente tecnológico claro), marca «Revisar categoría»; "
        "si hay indicios de contenido no original o hecho sin el equipo, marca «Posible contenido no original»; "
        "si hay contenido ofensivo/inapropiado, marca «Contenido inapropiado».\n"
        "6. Redacta una retroalimentación constructiva para el equipo de MÁXIMO 5 LÍNEAS que empiece por los puntos fuertes y luego dé las 2 áreas principales de mejora.\n"
        "DEVUELVE ÚNICAMENTE JSON VÁLIDO sin texto extra."
    )

    user_prompt = f"""
DURACIÓN DEL VIDEO: {_fmt_mmss(duration_sec)} ({duration_sec:.0f} segundos; máximo oficial 05:00).
CATEGORÍA DECLARADA: {category} ({semester}.º semestre).

CRITERIOS A EVALUAR (EN ESTE ORDEN EXACTO):
{rubric_lines}

TRANSCRIPCIÓN CON MINUTOS:
{transcript_text[:13000]}

OBSERVACIONES VISUALES DE FOTOGRAMAS:
{visual_notes[:3000]}

DEVUELVE EXACTAMENTE ESTE JSON (justificaciones breves de máximo 18 palabras por criterio):
{{
  "scores": [
    {{
      "id": 1,
      "score": 3,
      "minute": "01:12",
      "evidence": "Qué se vio o escuchó en ese minuto y por qué corresponde al nivel (<=18 palabras)."
    }}
  ],
  "flags": [],
  "feedback_team": "Fortalezas: ... Áreas de mejora: 1) ... 2) ... (máximo 4 líneas breves)"
}}
""".strip()

    # Multi-pass 12-criterion Phase 2 JSON evaluation runs 2-3 sequential passes inside one HTTP request
    # (Cloudflare 100s origin timeout), so use fast DeepInfra 72B primary with Chicago `gim-llm` fallback.
    eval_agent_key = "leon" if int(semester) == 2 else "alex"
    for prefer_ch in (False, True):
        try:
            raw, _prov = llm_chat_sync(
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                agent_key=eval_agent_key,
                max_tokens=1500,
                temperature=0.1,
                chicago_timeout=45.0,
                deepinfra_timeout=60,
                json_mode=True,
                prefer_chicago=prefer_ch,
            )
            raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
            m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
            if m:
                parsed = json.loads(m.group(0))
                if isinstance(parsed, dict) and isinstance(parsed.get("scores"), list):
                    return _enforce_anchor_guardrails(parsed, rubric_ordered)
        except Exception:
            continue

    # Emergency deterministic fallback if DeepInfra is unreachable
    fallback_scores = []
    for c in rubric_ordered:
        fallback_scores.append(
            {
                "id": c["id"],
                "score": 2,
                "minute": "00:00",
                "evidence": "Evaluación de respaldo: el servicio DeepInfra estuvo temporalmente ocupado; requiere revisión humana.",
            }
        )
    return {
        "scores": fallback_scores,
        "flags": ["Requiere revisión humana (respaldo)"],
        "feedback_team": "Fortalezas: El equipo entregó su videopitch dentro del sistema.\nÁreas de mejora: 1) Confirmar evidencia observable y demostración clara del prototipo. 2) Revisar la evaluación con el Comité del UChallenge.",
    }


def _enforce_anchor_guardrails(parsed: Dict[str, Any], rubric: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Garantiza por código que ningún puntaje 4 o 5 carezca de evidencia observable y minuto MM:SS."""
    by_id: Dict[int, Dict[str, Any]] = {}
    for item in parsed.get("scores") or []:
        try:
            cid = int(item.get("id"))
        except Exception:
            continue
        sc = int(round(float(item.get("score") or 1)))
        sc = max(1, min(5, sc))
        minute = str(item.get("minute") or "").strip()
        ev = str(item.get("evidence") or "").strip()
        has_valid_ts = bool(re.match(r"^\d{1,2}:\d{2}$", minute))
        if sc >= 4 and (not has_valid_ts or len(ev) < 18):
            sc = 3
            ev = (ev + " [Ajustado automáticamente a 3 por falta de minuto MM:SS o evidencia observable explícita.]").strip()
        if not has_valid_ts:
            minute = "00:00"
        by_id[cid] = {"id": cid, "score": sc, "minute": minute, "evidence": ev or "Sin evidencia observable en el video."}

    normalized = []
    for c in rubric:
        normalized.append(
            by_id.get(
                c["id"],
                {"id": c["id"], "score": 1, "minute": "00:00", "evidence": "No se abordó en el videopitch."},
            )
        )

    # Cap feedback strictly to <= 5 lines
    fb_raw = str(parsed.get("feedback_team") or "").strip()
    fb_lines = [ln.strip() for ln in fb_raw.splitlines() if ln.strip()][:5]
    parsed["scores"] = normalized
    parsed["feedback_team"] = "\n".join(fb_lines)
    return parsed


def evaluate_videopitch(
    *,
    agent_key: str,
    semester: int,
    category: str,
    team_name: str,
    members_text: str,
    video_path: Optional[Path] = None,
    video_url: Optional[str] = None,
    manual_transcript: Optional[str] = None,
    manual_duration_sec: Optional[float] = None,
    batch_id: str = "",
) -> Dict[str, Any]:
    """
    Flujo completo oficial (Sección 8.2):
    Verificación técnica -> Rúbrica oficial -> Transcripción + Visión ->
    Pase 1 -> Pase 2 (orden distinto) -> Pase 3 (mediana si delta >= 2) -> Puntaje ponderado + Flags.
    """
    agent_name = "León" if agent_key == "leon" else "Alex"
    rubric, rubric_label = get_fase2_rubric(semester, category)
    flags: List[str] = []
    work_dir = Path(tempfile.mkdtemp(prefix=f"anahuac_{agent_key}_"))

    try:
        source_type = _detect_source_type(video_url or (str(video_path) if video_path else "mp4"))
        video_ref = video_url or (video_path.name if video_path else "transcripcion_directa")
        local_video = video_path
        duration_sec = float(manual_duration_sec or 0.0)
        transcript_segs: List[Dict[str, Any]] = []
        visual_notes = ""

        if manual_transcript and manual_transcript.strip() and not local_video and not video_url:
            # Permite pruebas rápidas / calibración por transcripción cuando no se adjunta archivo binario
            source_type = "transcript_test"
            clean_m, pii_hits = detect_and_redact_pii(manual_transcript.strip())
            if pii_hits:
                flags.append("Datos personales visibles")
            duration_sec = duration_sec or 210.0
            transcript_segs = [{"start": 0.0, "end": duration_sec, "mmss": "00:00", "text": clean_m}]
            visual_notes = "Evaluación ejecutada en modo transcripción/guion de prueba (sin archivo de video adjunto)."
        else:
            if not local_video and video_url:
                downloaded, source_type, dl_err = download_video_from_url(video_url, work_dir)
                if not downloaded:
                    return _build_technical_error_result(
                        agent_key=agent_key,
                        semester=semester,
                        category=category,
                        team_name=team_name,
                        members_text=members_text,
                        source_type=source_type,
                        video_ref=video_ref,
                        batch_id=batch_id,
                        reason=dl_err or "El enlace de video no se pudo abrir.",
                    )
                local_video = downloaded

            if not local_video or not local_video.exists():
                return _build_technical_error_result(
                    agent_key=agent_key,
                    semester=semester,
                    category=category,
                    team_name=team_name,
                    members_text=members_text,
                    source_type=source_type,
                    video_ref=video_ref,
                    batch_id=batch_id,
                    reason="No se recibió archivo MP4 ni enlace válido.",
                )

            probe = probe_video_technical(local_video)
            duration_sec = float(probe.get("duration_sec") or 0.0)
            if not probe.get("ok"):
                return _build_technical_error_result(
                    agent_key=agent_key,
                    semester=semester,
                    category=category,
                    team_name=team_name,
                    members_text=members_text,
                    source_type=source_type,
                    video_ref=video_ref,
                    batch_id=batch_id,
                    reason=probe.get("error") or "Video dañado o sin audio.",
                )

            # Sec. 11: Si excede 5 min, SE EVALÚA Y SE MARCA «Excede 5 min»
            if duration_sec > MAX_DURATION_SEC:
                flags.append("Excede 5 min")

            transcript_segs, pii_audio = transcribe_video_audio(local_video, work_dir)
            if not transcript_segs:
                return _build_technical_error_result(
                    agent_key=agent_key,
                    semester=semester,
                    category=category,
                    team_name=team_name,
                    members_text=members_text,
                    source_type=source_type,
                    video_ref=video_ref,
                    batch_id=batch_id,
                    reason="Audio inaudible o sin voz detectable en español.",
                )
            visual_notes, pii_visual = inspect_video_keyframes(local_video, duration_sec, work_dir)
            if pii_audio or pii_visual:
                flags.append("Datos personales visibles")

        transcript_text = "\n".join(f"[{s['mmss']}] {s['text']}" for s in transcript_segs)

        # --- PASE 1 (Orden oficial) ---
        pass1 = _run_single_rubric_pass(
            agent_name=agent_name,
            semester=semester,
            category=category,
            rubric_ordered=rubric,
            transcript_text=transcript_text,
            visual_notes=visual_notes,
            duration_sec=duration_sec,
            pass_label="PRIMERA EVALUACIÓN INDEPENDIENTE",
        )

        # --- PASE 2 (Orden distinto / invertido-barajado determinísticamente) ---
        rng = random.Random(f"{team_name}-{semester}-{category}-pass2")
        rubric_p2 = list(rubric)
        rng.shuffle(rubric_p2)
        pass2 = _run_single_rubric_pass(
            agent_name=agent_name,
            semester=semester,
            category=category,
            rubric_ordered=rubric_p2,
            transcript_text=transcript_text,
            visual_notes=visual_notes,
            duration_sec=duration_sec,
            pass_label="SEGUNDA EVALUACIÓN INDEPENDIENTE (ORDEN ALTERNO DE CRITERIOS)",
        )

        p1_map = {s["id"]: s for s in pass1["scores"]}
        p2_map = {s["id"]: s for s in pass2["scores"]}
        deltas = [abs(p1_map[c["id"]]["score"] - p2_map[c["id"]]["score"]) for c in rubric]
        needs_third = any(d >= 2 for d in deltas)
        mean_delta = round(sum(deltas) / max(1, len(deltas)), 3)

        pass3: Dict[str, Any] = {}
        p3_map: Dict[int, Dict[str, Any]] = {}
        if needs_third:
            rng3 = random.Random(f"{team_name}-{semester}-{category}-pass3")
            rubric_p3 = list(rubric)
            rng3.shuffle(rubric_p3)
            pass3 = _run_single_rubric_pass(
                agent_name=agent_name,
                semester=semester,
                category=category,
                rubric_ordered=rubric_p3,
                transcript_text=transcript_text,
                visual_notes=visual_notes,
                duration_sec=duration_sec,
                pass_label="TERCERA EVALUACIÓN DE DESEMPATE (MEDIANA)",
            )
            p3_map = {s["id"]: s for s in pass3["scores"]}

        # Consolidate final score per criterion
        final_scores: List[Dict[str, Any]] = []
        weighted_sum = 0.0
        for c in rubric:
            cid = c["id"]
            s1 = p1_map[cid]
            s2 = p2_map[cid]
            if needs_third and cid in p3_map and abs(s1["score"] - s2["score"]) >= 2:
                s3 = p3_map[cid]
                final_val = int(round(statistics.median([s1["score"], s2["score"], s3["score"]])))
                chosen = s3 if s3["score"] == final_val else (s1 if s1["score"] == final_val else s2)
                third_used = True
            else:
                final_val = int(round((s1["score"] + s2["score"]) / 2.0))
                chosen = s1 if abs(s1["score"] - final_val) <= abs(s2["score"] - final_val) else s2
                third_used = False

            weighted_sum += final_val * (float(c["weight"]) / 100.0)
            final_scores.append(
                {
                    "id": cid,
                    "key": c.get("key", f"c{cid}"),
                    "tag": c.get("tag", ""),
                    "question": c["question"],
                    "weight": float(c["weight"]),
                    "pass1": s1["score"],
                    "pass2": s2["score"],
                    "pass3": p3_map[cid]["score"] if (needs_third and cid in p3_map) else None,
                    "third_pass_used": third_used,
                    "score": final_val,
                    "anchor_label": ANCHOR_SCALE_1_5.get(final_val, {}).get("label", ""),
                    "minute": chosen["minute"],
                    "evidence": chosen["evidence"],
                }
            )

        weighted_score = round(weighted_sum, 2)

        for flg in (pass1.get("flags") or []) + (pass2.get("flags") or []):
            if flg and flg not in flags:
                flags.append(flg)

        feedback_team = pass1.get("feedback_team") or pass2.get("feedback_team") or ""
        return {
            "batch_id": batch_id,
            "agent_key": agent_key,
            "semester": int(semester),
            "category": category,
            "rubric_label": rubric_label,
            "team_name": team_name,
            "members_text": members_text,
            "source_type": source_type,
            "video_ref": video_ref,
            "duration_sec": round(duration_sec, 1),
            "duration_mmss": _fmt_mmss(duration_sec),
            "transcript": transcript_segs,
            "visual_notes": visual_notes,
            "pass1": pass1,
            "pass2": pass2,
            "pass3": pass3,
            "final_scores": final_scores,
            "weighted_score": weighted_score,
            "feedback_team": feedback_team,
            "flags": flags,
            "needs_third_pass": needs_third,
            "mean_pass_delta": mean_delta,
            "proposal_status": "Evaluado",
            "audit_sample_10pct": False,
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def _build_technical_error_result(
    *,
    agent_key: str,
    semester: int,
    category: str,
    team_name: str,
    members_text: str,
    source_type: str,
    video_ref: str,
    batch_id: str,
    reason: str,
) -> Dict[str, Any]:
    """Caso especial 8.8: Video que no abre, sin audio o incompleto -> No califica, marca Problema técnico."""
    return {
        "batch_id": batch_id,
        "agent_key": agent_key,
        "semester": int(semester),
        "category": category,
        "team_name": team_name,
        "members_text": members_text,
        "source_type": source_type,
        "video_ref": video_ref,
        "duration_sec": 0.0,
        "duration_mmss": "00:00",
        "transcript": [],
        "visual_notes": reason,
        "pass1": {},
        "pass2": {},
        "pass3": {},
        "final_scores": [],
        "weighted_score": 0.0,
        "feedback_team": f"No se pudo evaluar por problema técnico ({reason}). Solicitar revisión humana o reenvío al Comité del UChallenge.",
        "flags": ["Problema técnico"],
        "needs_third_pass": False,
        "mean_pass_delta": 0.0,
        "proposal_status": "Problema técnico",
        "audit_sample_10pct": False,
    }


def _tiebreaker_tuple(rec: Dict[str, Any]) -> Tuple[float, float, float, float]:
    """Desempates oficiales Sec. 8.4: (puntaje ponderado, criterio de mayor peso, prototipo, validación)."""
    scores = rec.get("final_scores") or []
    w_score = float(rec.get("weighted_score") or 0.0)
    if not scores:
        return (w_score, 0.0, 0.0, 0.0)
    max_w = max(float(s.get("weight") or 0.0) for s in scores)
    top_weight_avg = statistics.mean([float(s.get("score") or 0) for s in scores if float(s.get("weight") or 0) == max_w])
    proto_scores = [float(s.get("score") or 0) for s in scores if s.get("tag") == "prototipo"]
    valid_scores = [float(s.get("score") or 0) for s in scores if s.get("tag") == "validacion"]
    return (
        w_score,
        top_weight_avg,
        statistics.mean(proto_scores) if proto_scores else 0.0,
        statistics.mean(valid_scores) if valid_scores else 0.0,
    )


def compute_top80_ranking_and_reliability(records: List[Dict[str, Any]], top_n: int = 80) -> Dict[str, Any]:
    """
    Aplica las reglas oficiales de Sec. 8.4, 8.5 y Sec. 11:
    - Propuesta de los 80 mejores puntajes por semestre (y calcula también cuota proporcional por categoría).
    - Desempates oficiales (mayor peso -> prototipo -> validación -> revisión humana).
    - Zona de revisión humana: lugares 71 a 90 y todos los videos con banderas especiales.
    - Muestra de auditoría al azar del 10 % del resto de los videos.
    - Reporte de confiabilidad (% 3.ª evaluación y diferencia promedio entre pases).
    """
    valid = [r for r in records if "Problema técnico" not in (r.get("flags") or [])]
    tech_err = [r for r in records if "Problema técnico" in (r.get("flags") or [])]

    # Sort overall by official tie-breakers
    valid.sort(key=_tiebreaker_tuple, reverse=True)

    # Detect exact persistent ties around cutoff #80
    for idx, r in enumerate(valid):
        r["rank_overall"] = idx + 1
        flgs = [f for f in (r.get("flags") or []) if f != "Zona de revisión (#71-90)" and f != "Empate en frontera → Revisión humana"]
        if 71 <= r["rank_overall"] <= 90:
            flgs.append("Zona de revisión (#71-90)")
        if idx > 0 and _tiebreaker_tuple(r) == _tiebreaker_tuple(valid[idx - 1]) and 70 <= r["rank_overall"] <= 91:
            flgs.append("Empate en frontera → Revisión humana")
        r["flags"] = flgs

        if 71 <= r["rank_overall"] <= 90 or any(
            f in flgs for f in ("Revisar categoría", "Posible contenido no original", "Contenido inapropiado", "Empate en frontera → Revisión humana")
        ):
            r["proposal_status"] = "En zona de revisión"
        elif r["rank_overall"] <= top_n:
            r["proposal_status"] = "Seleccionado (Propuesta Top 80)"
        else:
            r["proposal_status"] = "No seleccionado"
        r["audit_sample_10pct"] = False

    # Rank within each category + compute proportional quota (informational for Committee)
    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for r in valid:
        by_cat.setdefault(r.get("category") or "Emprendimiento", []).append(r)

    category_quotas: Dict[str, Dict[str, int]] = {}
    total_valid = len(valid)
    for cat, items in by_cat.items():
        items.sort(key=_tiebreaker_tuple, reverse=True)
        for i, item in enumerate(items):
            item["rank_in_category"] = i + 1
        prop_quota = int(round(top_n * len(items) / total_valid)) if total_valid else 0
        category_quotas[cat] = {"videos": len(items), "cuota_proporcional_sugerida": prop_quota}

    # 10% random audit sample outside review zone (deterministic seed for reproducibility)
    audit_pool = [r for r in valid if r["proposal_status"] != "En zona de revisión"]
    if audit_pool:
        k_audit = max(1, int(math.ceil(len(audit_pool) * 0.10)))
        rng = random.Random(f"anahuac-audit-{len(valid)}")
        for picked in rng.sample(audit_pool, min(k_audit, len(audit_pool))):
            picked["audit_sample_10pct"] = True

    for t in tech_err:
        t["rank_overall"] = 0
        t["rank_in_category"] = 0
        t["proposal_status"] = "Problema técnico"
        t["audit_sample_10pct"] = False

    all_ranked = valid + tech_err
    n_third = sum(1 for r in valid if r.get("needs_third_pass"))
    mean_delta = round(statistics.mean([float(r.get("mean_pass_delta") or 0.0) for r in valid]), 3) if valid else 0.0

    reliability = {
        "total_videos": len(all_ranked),
        "evaluados": len(valid),
        "problemas_tecnicos": len(tech_err),
        "porcentaje_tercera_evaluacion": round((100.0 * n_third / len(valid)), 1) if valid else 0.0,
        "diferencia_promedio_entre_pases": mean_delta,
        "en_zona_revision": sum(1 for r in valid if r["proposal_status"] == "En zona de revisión"),
        "muestra_auditoria_10pct": sum(1 for r in valid if r.get("audit_sample_10pct")),
        "cuotas_categoria": category_quotas,
        "nota_comite": "Los evaluadores IA solo PROPONEN. La decisión final corresponde exclusivamente al Comité del UChallenge.",
    }
    return {"ranked": all_ranked, "reliability": reliability}


def compute_calibration_report(human_vs_ai: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Sección 8.5: Compara calificaciones del agente contra el jurado humano (conjunto de 10 videos).
    Criterio de liberación: >= 80 % coincidencia dentro de ±1 punto por criterio y orden similar.
    """
    total_pairs = 0
    within_1 = 0
    abs_diffs: List[float] = []
    human_totals: List[float] = []
    ai_totals: List[float] = []

    for item in human_vs_ai:
        h_scores = item.get("human_scores") or {}
        a_scores = item.get("ai_scores") or {}
        for k, hv in h_scores.items():
            if str(k) in a_scores:
                diff = abs(float(hv) - float(a_scores[str(k)]))
                abs_diffs.append(diff)
                total_pairs += 1
                if diff <= 1.0:
                    within_1 += 1
        if "human_weighted" in item and "ai_weighted" in item:
            human_totals.append(float(item["human_weighted"]))
            ai_totals.append(float(item["ai_weighted"]))

    agreement_pct = round(100.0 * within_1 / total_pairs, 1) if total_pairs else 0.0
    mae = round(statistics.mean(abs_diffs), 3) if abs_diffs else 0.0
    passed = agreement_pct >= 80.0 and total_pairs > 0
    return {
        "videos_comparados": len(human_vs_ai),
        "criterios_comparados": total_pairs,
        "coincidencia_mas_menos_1_pct": agreement_pct,
        "mae_por_criterio": mae,
        "umbral_oficial_pct": 80.0,
        "estado": "LISTO PARA LIBERAR (>= 80%)" if passed else "REQUIERE AJUSTE / MÁS VIDEOS DE CALIBRACIÓN",
    }


def export_evaluations_to_excel_bytes(ranked: List[Dict[str, Any]], reliability: Dict[str, Any], semester: int) -> bytes:
    """Genera libro Excel (.xlsx) oficial para el Comité del UChallenge (Sec. 8.6)."""
    import openpyxl
    from openpyxl.styles import Font, PatternFill

    wb = openpyxl.Workbook()
    ws1 = wb.active
    ws1.title = "Ranking_Propuesta_Top80"

    hdr_fill = PatternFill("solid", fgColor="231F20")
    hdr_font = Font(color="FFFFFF", bold=True)
    headers1 = [
        "Lugar General", "Lugar Categoría", "Equipo", "Integrantes", "Semestre",
        "Categoría", "Duración", "Puntaje Ponderado (1-5)", "Propuesta",
        "Auditoría 10%", "3.ª Eval.", "Delta Pases", "Marcas Especiales",
        "Retroalimentación al Equipo (<=5 líneas)", "Enlace / Archivo",
    ]
    ws1.append(headers1)
    for cell in ws1[1]:
        cell.fill = hdr_fill
        cell.font = hdr_font

    for r in ranked:
        ws1.append([
            r.get("rank_overall") or "—",
            r.get("rank_in_category") or "—",
            r.get("team_name"),
            r.get("members_text"),
            f"{r.get('semester')}.º",
            r.get("category"),
            _fmt_mmss(float(r.get("duration_sec") or 0)),
            r.get("weighted_score"),
            r.get("proposal_status"),
            "SÍ" if r.get("audit_sample_10pct") else "No",
            "SÍ" if r.get("needs_third_pass") else "No",
            r.get("mean_pass_delta"),
            ", ".join(r.get("flags") or []) or "Ninguna",
            r.get("feedback_team"),
            r.get("video_ref"),
        ])

    ws2 = wb.create_sheet("Detalle_Criterios_Minuto")
    headers2 = ["Equipo", "Categoría", "Criterio #", "Pregunta de Rúbrica", "Peso %", "Pase 1", "Pase 2", "Pase 3", "Calif. Final", "Nivel", "Minuto (MM:SS)", "Evidencia Observable"]
    ws2.append(headers2)
    for cell in ws2[1]:
        cell.fill = hdr_fill
        cell.font = hdr_font

    for r in ranked:
        for s in (r.get("final_scores") or []):
            ws2.append([
                r.get("team_name"),
                r.get("category"),
                s.get("id"),
                s.get("question"),
                s.get("weight"),
                s.get("pass1"),
                s.get("pass2"),
                s.get("pass3") if s.get("pass3") is not None else "—",
                s.get("score"),
                s.get("anchor_label"),
                s.get("minute"),
                s.get("evidence"),
            ])

    ws3 = wb.create_sheet("Resumen_Jurado_Confiabilidad")
    ws3.append(["Universidad Anáhuac Mayab · UChallenge XVIII · Reporte para el Comité", f"{semester}.º Semestre"])
    ws3.append(["Aviso", reliability.get("nota_comite")])
    ws3.append(["Copyright", COPYRIGHT_TEXT])
    ws3.append(["Generado", datetime.now().isoformat(timespec="seconds")])
    ws3.append([])
    for k, v in reliability.items():
        if k not in ("cuotas_categoria", "nota_comite"):
            ws3.append([k, str(v)])
    ws3.append([])
    ws3.append(["Categoría", "Videos Evaluados", "Cuota Proporcional Sugerida (de 80)"])
    for cat, info in (reliability.get("cuotas_categoria") or {}).items():
        ws3.append([cat, info.get("videos"), info.get("cuota_proporcional_sugerida")])

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def export_evaluations_to_csv_bytes(ranked: List[Dict[str, Any]]) -> bytes:
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow([
        "Lugar_General", "Lugar_Categoria", "Equipo", "Integrantes", "Semestre", "Categoria",
        "Duracion_MMSS", "Puntaje_Ponderado", "Propuesta", "Auditoria_10pct", "Tercera_Eval",
        "Delta_Pases", "Marcas", "Retroalimentacion_Equipo", "Video_Ref",
    ])
    for r in ranked:
        w.writerow([
            r.get("rank_overall") or "",
            r.get("rank_in_category") or "",
            r.get("team_name"),
            r.get("members_text"),
            r.get("semester"),
            r.get("category"),
            _fmt_mmss(float(r.get("duration_sec") or 0)),
            r.get("weighted_score"),
            r.get("proposal_status"),
            "SI" if r.get("audit_sample_10pct") else "NO",
            "SI" if r.get("needs_third_pass") else "NO",
            r.get("mean_pass_delta"),
            " | ".join(r.get("flags") or []),
            (r.get("feedback_team") or "").replace("\n", " "),
            r.get("video_ref"),
        ])
    return out.getvalue().encode("utf-8-sig")
