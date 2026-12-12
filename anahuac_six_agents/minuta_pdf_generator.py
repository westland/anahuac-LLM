"""
Generador Institucional de Minuta de Sesión en PDF (Sección 7 — Especificación v1.1)
Obligatoria para los 4 agentes conversacionales: Camila (2.º), Valeria (4.º), Diego (2.º) y Mateo (4.º).

Estructura fija (1–2 páginas en español, dentro del mismo PDF):
  - Encabezado institucional + logo Universidad Anáhuac Mayab
  - Parte A · Para el equipo (A1–A10, incluyendo bloque específico por agente de Sec. 7.3)
  - Parte B · Recomendaciones para el profesor (B1–B8, B2 en formato estricto de 4 partes:
    Aspecto / Por qué importa / Qué puede hacer el profesor / Pregunta o actividad sugerida)
  - Pie de página: © J. Christopher Westland, todos los derechos reservados
  - Nombre de archivo: Minuta_[Agente]_[Equipo]_[Sesión]_[AAAA-MM-DD].pdf

© J. Christopher Westland, todos los derechos reservados
"""

import json
import re
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agents_config import (
    BASE_DIR,
    COPYRIGHT_TEXT,
    DEEP_REASONING_MODEL,
    LIVE_CHAT_MODEL,
    detect_and_redact_pii,
    llm_chat_sync,
    load_agents_config,
)

MINUTAS_DIR = BASE_DIR / "minutas"
MINUTAS_DIR.mkdir(parents=True, exist_ok=True)
LOGO_PATH = BASE_DIR / "static" / "anahuac_mayab_highres.png"

NOT_COVERED = "No se abordó en esta sesión"


def _slug(val: str, fallback: str = "SinDato", max_len: int = 34) -> str:
    norm = unicodedata.normalize("NFKD", val or "")
    ascii_only = "".join(c for c in norm if not unicodedata.combining(c))
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", ascii_only).strip("_")
    return (cleaned[:max_len] or fallback)


def build_minuta_filename(agent_name: str, team_name: str, session_label: str, date_str: Optional[str] = None) -> str:
    dstr = date_str or datetime.now().strftime("%Y-%m-%d")
    ses_short = (session_label or "Sesion").split("·")[0].strip()
    return f"Minuta_{_slug(agent_name, 'Agente', 16)}_{_slug(team_name, 'Equipo', 28)}_{_slug(ses_short, 'S', 18)}_{dstr}.pdf"


def _call_deepinfra_json(
    prompt_system: str,
    prompt_user: str,
    timeout: int = 55,
    agent_key: str = "camila",
) -> Optional[Dict[str, Any]]:
    """Synthesize institutional Minuta JSON using Chicago primary (concise sessions) with automatic DeepInfra failover."""
    prefer_chicago = len(prompt_user) < 2600
    try:
        raw, _prov = llm_chat_sync(
            messages=[
                {"role": "system", "content": prompt_system},
                {"role": "user", "content": prompt_user},
            ],
            agent_key=agent_key,
            max_tokens=1400,
            temperature=0.15,
            chicago_timeout=min(42.0, float(timeout)),
            deepinfra_timeout=timeout,
            json_mode=True,
            prefer_chicago=prefer_chicago,
        )
        raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if m:
            parsed = json.loads(m.group(0))
            if isinstance(parsed, dict):
                return parsed
    except Exception:
        pass
    return None


def _sanitize_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        clean, _ = detect_and_redact_pii(obj)
        return clean.strip()
    if isinstance(obj, list):
        return [_sanitize_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _sanitize_obj(v) for k, v in obj.items()}
    return obj


def extract_minuta_structured(
    session: Dict[str, Any],
    messages: List[Dict[str, Any]],
    is_partial: bool = False,
) -> Dict[str, Any]:
    agents = load_agents_config()
    agent_key = session.get("agent_key", "camila")
    agent = agents.get(agent_key, agents["camila"])

    # Compute duration
    try:
        t0 = datetime.fromisoformat(session.get("started_at", ""))
        t1 = datetime.fromisoformat(session.get("updated_at", ""))
        dur_min = max(1, int(round((t1 - t0).total_seconds() / 60.0)))
    except Exception:
        dur_min = max(1, len(messages) * 2)

    date_str = datetime.now().strftime("%Y-%m-%d")
    transcript_lines = []
    for m in messages:
        role_lbl = "EQUIPO" if m.get("role") == "user" else agent["name"].upper()
        clean_txt, _ = detect_and_redact_pii(str(m.get("content") or ""))
        transcript_lines.append(f"{role_lbl}: {clean_txt}")
    transcript_blob = "\n".join(transcript_lines) if transcript_lines else "(Sin mensajes registrados aún)"

    do_it_count = int(session.get("do_it_for_me_count") or 0)
    pii_count = int(session.get("pii_alerts_count") or 0)

    sys_prompt = (
        "Eres el motor institucional de redacción de Minutas de Sesión de la Universidad Anáhuac Mayab.\n"
        "DEVUELVE ÚNICAMENTE UN OBJETO JSON VÁLIDO (sin texto fuera del JSON, sin bloques markdown).\n"
        "REGLAS ESTRICTAS (Sección 7):\n"
        "1. Usa EXCLUSIVAMENTE lo ocurrido en la transcripción. NUNCA inventes datos, decisiones, entrevistas ni hechos.\n"
        f'2. Si algún apartado no se trató en la conversación, escribe literalmente "{NOT_COVERED}".\n'
        "3. Distingue explícitamente las decisiones del equipo («Decisión del equipo: ...») de las sugerencias del agente («Sugerencia del agente: ...»).\n"
        "4. Privacidad: SOLO nombre del equipo y nombres de integrantes; CERO teléfonos, correos, matrículas o datos de entrevistados.\n"
        "5. Parte B (para el profesor) debe redactarse con tono profesional, objetivo y constructivo (el equipo también la leerá).\n"
        "6. CADA elemento de B2 (aspectos que requieren atención) DEBE tener las 4 llaves exactas: "
        '"aspecto", "por_que_importa", "que_puede_hacer_profesor", "sugerencia".\n'
        '7. B1 "semaforo" debe ser exactamente uno de: "Verde", "Amarillo" o "Rojo".\n'
    )

    user_prompt = f"""
METADATOS DE SESIÓN:
- Agente: {agent['name']} ({agent['short_role']})
- Materia: {agent['course_name']}
- Semestre: {agent['semester']}.º semestre
- Sesión: {session.get('session_label') or agent['sessions'][0]}
- Equipo: {session.get('team_name') or 'Equipo Anáhuac'}
- Integrantes: {session.get('members_text') or 'No especificados'}
- Proyecto: {session.get('project_name') or 'En definición'}
- Categoría: {session.get('category') or 'Emprendimiento'}
- Fecha: {date_str} | Duración estimada: {dur_min} min | Minuta parcial: {"Sí" if is_partial else "No"}
- Alertas automáticas detectadas: peticiones "hazlo por mí" = {do_it_count}; intentos de compartir datos personales = {pii_count}.

ELEMENTO ESPECÍFICO DEL AGENTE PARA A4: {agent['minuta_specific_a4']}
ELEMENTO ESPECÍFICO PARA A5–A8: {agent['minuta_specific_a5_a8']}
ENFOQUE DE PARTE B: {agent['minuta_part_b_focus']}

TRANSCRIPCIÓN REAL DE LA SESIÓN:
{transcript_blob[:12000]}

ESQUEMA JSON EXACTO A DEVOLVER:
{{
  "a2_objetivo": "Una frase clara del objetivo de la sesión",
  "a3_temas": ["Viñeta 1", "Viñeta 2", "Viñeta 3"],
  "a4_hallazgos": ["Hecho concreto 1 con evidencia mencionada", "..."],
  "a4_tabla_especifica_titulo": "Título de la tabla propia del agente (Matriz D/F/V | Supuestos y D/F/V | Estado de Prototipo | Preguntas de Mateo por Criterio)",
  "a4_tabla_headers": ["Columna 1", "Columna 2", "Columna 3", "Columna 4"],
  "a4_tabla_rows": [["fila1_c1", "fila1_c2", "fila1_c3", "fila1_c4"]],
  "a5_decisiones": ["Decisión del equipo: ... -> Razón: ..."],
  "a6_areas_oportunidad": ["Área específica -> Criterio o entregable que afecta"],
  "a7_compromisos": [
    {{"compromiso": "Verbo de acción concreto", "responsable": "Integrante o Equipo", "fecha": "Fecha concreta", "prioridad": "Debe/Debería/Podría", "listo_cuando": "Evidencia medible"}}
  ],
  "a8_proximos_pasos": ["Paso 1", "Paso 2"],
  "a9_recomendaciones_agente": ["Sugerencia 1 (con su razón)", "Sugerencia 2 (con su razón)"],
  "b1_semaforo": "Verde | Amarillo | Rojo",
  "b1_resumen": "Resumen ejecutivo de máximo 2 líneas sobre el estado real del proyecto.",
  "b2_atencion": [
    {{
      "aspecto": "Qué observó exactamente el agente",
      "por_que_importa": "Qué criterio de rúbrica, hito o entregable afecta",
      "que_puede_hacer_profesor": "Acción concreta sugerida al profesor",
      "sugerencia": "Pregunta, ejercicio o actividad específica para usar en clase"
    }}
  ],
  "b3_conceptos_no_comprendidos": ["Concepto -> cómo se notó en la sesión"],
  "b4_desviaciones": "Se esperaba... / Ocurrió... (o No se abordó en esta sesión)",
  "b5_contenidos_reforzar": ["Tema -> actividad sugerida"],
  "b6_seguimiento_compromisos": ["Compromiso (A7) -> cuándo revisarlo"],
  "b7_fortalezas_y_retos": {{
    "fortaleza": "Al menos 1 fortaleza concreta observada",
    "reto": "Un reto específico para elevar el nivel del equipo"
  }},
  "b8_alertas_uso": ["Solo si ocurrieron alertas reales; si no, lista vacía"]
}}
""".strip()

    parsed = _call_deepinfra_json(sys_prompt, user_prompt, agent_key=agent_key)
    if not parsed:
        # Deterministic fallback grounded strictly in actual messages (never invents facts)
        user_msgs = [m["content"] for m in messages if m.get("role") == "user"]
        asst_msgs = [m["content"] for m in messages if m.get("role") == "assistant"]
        parsed = {
            "a2_objetivo": f"Acompañamiento con {agent['name']} ({agent['short_role']}) correspondiente a {session.get('session_label') or agent['sessions'][0]}.",
            "a3_temas": [f"Interacción registrada ({len(messages)} turnos de diálogo)."] if messages else [NOT_COVERED],
            "a4_hallazgos": [f"Aporte del equipo: {u[:180]}" for u in user_msgs[:3]] or [NOT_COVERED],
            "a4_tabla_especifica_titulo": f"Registro específico de {agent['name']}",
            "a4_tabla_headers": ["Elemento", "Observación en sesión"],
            "a4_tabla_rows": [[agent["minuta_specific_a4"][:90], (user_msgs[-1][:140] if user_msgs else NOT_COVERED)]],
            "a5_decisiones": [NOT_COVERED],
            "a6_areas_oportunidad": ["Completar evidencia empírica verificable antes del siguiente entregable."] if messages else [NOT_COVERED],
            "a7_compromisos": [],
            "a8_proximos_pasos": ["Completar espacio A10 del equipo y subir la minuta a Brightspace."],
            "a9_recomendaciones_agente": [f"Sugerencia de {agent['name']}: {a[:180]}" for a in asst_msgs[-2:]] or [NOT_COVERED],
            "b1_semaforo": "Amarillo",
            "b1_resumen": f"Sesión registrada con {len(messages)} intervenciones. Requiere revisión docente de evidencia y compromisos.",
            "b2_atencion": [
                {
                    "aspecto": "Se registró interacción inicial pendiente de profundizar evidencia verificable.",
                    "por_que_importa": f"Impacta el entregable: {agent['deliverable']}.",
                    "que_puede_hacer_profesor": "Revisar en clase la evidencia directa del usuario y las decisiones registradas.",
                    "sugerencia": "¿Qué prueba concreta con al menos 5 usuarios confirmará su supuesto principal esta semana?",
                }
            ],
            "b3_conceptos_no_comprendidos": [NOT_COVERED],
            "b4_desviaciones": NOT_COVERED,
            "b5_contenidos_reforzar": [NOT_COVERED],
            "b6_seguimiento_compromisos": [NOT_COVERED],
            "b7_fortalezas_y_retos": {
                "fortaleza": "El equipo inició la sesión de reflexión guiada con el agente." if messages else NOT_COVERED,
                "reto": "Respaldar cada afirmación con fuente y año verificables o pruebas con usuarios reales.",
            },
            "b8_alertas_uso": [],
        }

    # Inject programmatic B8 alerts (Spec Sec. 2: strike >= 3 on "hazlo por mí" + PII warning)
    alerts = list(parsed.get("b8_alertas_uso") or [])
    if do_it_count >= 3 and not any("hazlo por m" in str(a).lower() for a in alerts):
        alerts.insert(
            0,
            f"ALERTA REPETIDA («hazlo por mí»): El equipo solicitó {do_it_count} veces que el agente redactara, eligiera o resolviera la tarea por ellos.",
        )
    if pii_count > 0 and not any("personales" in str(a).lower() for a in alerts):
        alerts.append(
            f"ALERTA DE PRIVACIDAD: Se detectaron {pii_count} intento(s) de compartir datos personales (teléfonos, correos o matrículas); fueron redactados y omitidos de esta minuta."
        )
    parsed["b8_alertas_uso"] = alerts

    # Normalize semáforo
    sem_raw = str(parsed.get("b1_semaforo") or "Amarillo").strip().lower()
    if "verd" in sem_raw:
        semaforo = "Verde"
    elif "roj" in sem_raw:
        semaforo = "Rojo"
    else:
        semaforo = "Amarillo"
    parsed["b1_semaforo"] = semaforo

    # Attach clean header metadata
    parsed["header"] = {
        "institution": "Universidad Anáhuac Mayab · Ruta de Emprendimiento",
        "course_name": agent["course_name"],
        "semester": f"{agent['semester']}.º semestre",
        "agent_name": agent["name"],
        "agent_key": agent_key,
        "session_label": session.get("session_label") or agent["sessions"][0],
        "date_str": date_str,
        "duration_min": dur_min,
        "is_partial": is_partial,
        "deliverable": agent["deliverable"],
        "team_name": session.get("team_name") or "Equipo Anáhuac",
        "members_text": session.get("members_text") or "No especificados",
        "project_name": session.get("project_name") or "En definición",
        "category": session.get("category") or "Emprendimiento",
        "accent_hex": agent["color_hex"],
    }
    return _sanitize_obj(parsed)


def _esc(text: Any) -> str:
    s = str(text if text is not None else "")
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\n", "<br/>")
    )


def render_minuta_pdf(structured: Dict[str, Any]) -> Tuple[str, Path]:
    """Renderiza el PDF institucional de 1–2 páginas con ReportLab."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    hdr = structured["header"]
    filename = build_minuta_filename(
        hdr["agent_name"], hdr["team_name"], hdr["session_label"], hdr["date_str"]
    )
    out_path = MINUTAS_DIR / filename

    accent = colors.HexColor(hdr.get("accent_hex") or "#FF5900")
    charcoal = colors.HexColor("#231F20")
    muted = colors.HexColor("#52525B")
    soft_bg = colors.HexColor("#FAF8F5")
    border_col = colors.HexColor("#D4D4D8")

    styles = getSampleStyleSheet()
    st_title = ParagraphStyle("AnTitle", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=13, leading=16, textColor=colors.white)
    st_sub = ParagraphStyle("AnSub", parent=styles["Normal"], fontName="Helvetica", fontSize=8.5, leading=11, textColor=colors.HexColor("#FDE68A"))
    st_part = ParagraphStyle("AnPart", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=10.5, leading=13, textColor=colors.white)
    st_sec = ParagraphStyle("AnSec", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=9, leading=11.5, textColor=charcoal, spaceBefore=4, spaceAfter=1.5)
    st_body = ParagraphStyle("AnBody", parent=styles["Normal"], fontName="Helvetica", fontSize=8.3, leading=11, textColor=charcoal)
    st_small = ParagraphStyle("AnSmall", parent=styles["Normal"], fontName="Helvetica", fontSize=7.8, leading=10, textColor=muted)
    st_th = ParagraphStyle("AnTh", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=8, leading=10, textColor=colors.white)
    st_td = ParagraphStyle("AnTd", parent=styles["Normal"], fontName="Helvetica", fontSize=7.8, leading=10, textColor=charcoal)

    def _draw_footer(canvas_obj, doc_obj):
        canvas_obj.saveState()
        canvas_obj.setStrokeColor(border_col)
        canvas_obj.setLineWidth(0.5)
        canvas_obj.line(0.55 * inch, 0.48 * inch, letter[0] - 0.55 * inch, 0.48 * inch)
        canvas_obj.setFont("Helvetica", 7.5)
        canvas_obj.setFillColor(muted)
        canvas_obj.drawString(0.55 * inch, 0.34 * inch, f"{COPYRIGHT_TEXT}  ·  Universidad Anáhuac Mayab · Ruta de Emprendimiento 202710")
        canvas_obj.drawRightString(letter[0] - 0.55 * inch, 0.34 * inch, f"Página {doc_obj.page}")
        canvas_obj.restoreState()

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=letter,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.48 * inch,
        bottomMargin=0.62 * inch,
        title=f"Minuta de Sesión — {hdr['agent_name']} — {hdr['team_name']}",
        author="Universidad Anáhuac Mayab · Prof. J. Christopher Westland",
    )
    W = letter[0] - 1.1 * inch
    story: List[Any] = []

    # --- ENCABEZADO INSTITUCIONAL ---
    partial_tag = "  [MINUTA PARCIAL — SESIÓN INTERRUMPIDA]" if hdr.get("is_partial") else ""
    hdr_txt = Paragraph(
        f"<b>MINUTA OFICIAL DE SESIÓN{partial_tag}</b><br/>"
        f"<font size='8.5'>{_esc(hdr['institution'])} · {_esc(hdr['course_name'])}</font>",
        st_title,
    )
    meta_txt = Paragraph(
        f"<b>Agente:</b> {_esc(hdr['agent_name'])} ({_esc(hdr['semester'])})  |  "
        f"<b>Sesión:</b> {_esc(hdr['session_label'])}  |  "
        f"<b>Fecha:</b> {_esc(hdr['date_str'])}  |  "
        f"<b>Duración:</b> {hdr['duration_min']} min",
        st_sub,
    )
    if LOGO_PATH.exists():
        try:
            logo_img = Image(str(LOGO_PATH), width=0.58 * inch, height=0.58 * inch)
            banner_data = [[logo_img, [hdr_txt, Spacer(1, 3), meta_txt]]]
            banner_tbl = Table(banner_data, colWidths=[0.72 * inch, W - 0.72 * inch])
        except Exception:
            banner_tbl = Table([[[hdr_txt, Spacer(1, 3), meta_txt]]], colWidths=[W])
    else:
        banner_tbl = Table([[[hdr_txt, Spacer(1, 3), meta_txt]]], colWidths=[W])

    banner_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), charcoal),
                ("LINEBELOW", (0, 0), (-1, -1), 3, accent),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(banner_tbl)
    story.append(Spacer(1, 6))

    # --- PARTE A BANNER ---
    part_a_bar = Table([[Paragraph("PARTE A · PARA EL EQUIPO (A1–A10)", st_part)]], colWidths=[W])
    part_a_bar.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), accent),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(part_a_bar)
    story.append(Spacer(1, 4))

    # A1 Datos
    a1_tbl = Table(
        [
            [Paragraph(f"<b>A1. Equipo:</b> {_esc(hdr['team_name'])}", st_td), Paragraph(f"<b>Categoría:</b> {_esc(hdr['category'])}", st_td)],
            [Paragraph(f"<b>Integrantes:</b> {_esc(hdr['members_text'])}", st_td), Paragraph(f"<b>Proyecto:</b> {_esc(hdr['project_name'])}", st_td)],
            [Paragraph(f"<b>Entregable Brightspace:</b> {_esc(hdr['deliverable'])}", st_td), Paragraph("<b>Privacidad:</b> Sin teléfonos, correos ni matrículas.", st_td)],
        ],
        colWidths=[W * 0.56, W * 0.44],
    )
    a1_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), soft_bg),
                ("GRID", (0, 0), (-1, -1), 0.4, border_col),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
            ]
        )
    )
    story.append(a1_tbl)

    def _add_bullets(heading: str, items: Any):
        story.append(Paragraph(heading, st_sec))
        if isinstance(items, str):
            story.append(Paragraph(_esc(items or NOT_COVERED), st_body))
            return
        vals = [str(x).strip() for x in (items or []) if str(x).strip()]
        if not vals:
            story.append(Paragraph(NOT_COVERED, st_body))
            return
        for v in vals[:7]:
            story.append(Paragraph(f"• {_esc(v)}", st_body))

    # A2 & A3
    story.append(Paragraph("A2. Objetivo de la sesión", st_sec))
    story.append(Paragraph(_esc(structured.get("a2_objetivo") or NOT_COVERED), st_body))
    _add_bullets("A3. Temas abordados", structured.get("a3_temas"))
    _add_bullets("A4. Ideas, avances y hallazgos", structured.get("a4_hallazgos"))

    # A4 Agent-specific table (Spec 7.3)
    t_headers = structured.get("a4_tabla_headers") or []
    t_rows = structured.get("a4_tabla_rows") or []
    if t_headers and t_rows:
        t_title = structured.get("a4_tabla_especifica_titulo") or "Evidencia específica del agente"
        story.append(Paragraph(f"<i>{_esc(t_title)}</i>", st_small))
        ncols = max(1, min(len(t_headers), 5))
        t_data = [[Paragraph(_esc(h), st_th) for h in t_headers[:ncols]]]
        for r in t_rows[:6]:
            if isinstance(r, list):
                padded = (r + [""] * ncols)[:ncols]
                t_data.append([Paragraph(_esc(c or "—"), st_td) for c in padded])
        col_w = [W / ncols] * ncols
        spec_tbl = Table(t_data, colWidths=col_w, repeatRows=1)
        spec_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), charcoal),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, soft_bg]),
                    ("GRID", (0, 0), (-1, -1), 0.4, border_col),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )
        story.append(Spacer(1, 2))
        story.append(spec_tbl)

    # A5 & A6
    _add_bullets("A5. Decisiones del equipo y justificación", structured.get("a5_decisiones"))
    _add_bullets("A6. Áreas de oportunidad", structured.get("a6_areas_oportunidad"))

    # A7 Compromisos / Backlog
    story.append(Paragraph("A7. Compromisos y pendientes (y Backlog priorizado)", st_sec))
    comps = structured.get("a7_compromisos") or []
    if comps and isinstance(comps, list):
        is_diego = hdr.get("agent_key") == "diego"
        if is_diego:
            c_rows = [[
                Paragraph("Elemento / Compromiso", st_th),
                Paragraph("Prioridad", st_th),
                Paragraph("Responsable", st_th),
                Paragraph("Fecha", st_th),
                Paragraph("Listo cuando…", st_th),
            ]]
            for c in comps[:6]:
                if isinstance(c, dict):
                    c_rows.append([
                        Paragraph(_esc(c.get("compromiso") or "—"), st_td),
                        Paragraph(_esc(c.get("prioridad") or "Debe"), st_td),
                        Paragraph(_esc(c.get("responsable") or "Equipo"), st_td),
                        Paragraph(_esc(c.get("fecha") or "Próx. sesión"), st_td),
                        Paragraph(_esc(c.get("listo_cuando") or "Evidencia verificable"), st_td),
                    ])
            c_tbl = Table(c_rows, colWidths=[W * 0.32, W * 0.12, W * 0.15, W * 0.14, W * 0.27], repeatRows=1)
        else:
            c_rows = [[
                Paragraph("Compromiso", st_th),
                Paragraph("Responsable", st_th),
                Paragraph("Fecha compromiso", st_th),
            ]]
            for c in comps[:6]:
                if isinstance(c, dict):
                    c_rows.append([
                        Paragraph(_esc(c.get("compromiso") or "—"), st_td),
                        Paragraph(_esc(c.get("responsable") or "Equipo"), st_td),
                        Paragraph(_esc(c.get("fecha") or "Próxima sesión"), st_td),
                    ])
            c_tbl = Table(c_rows, colWidths=[W * 0.58, W * 0.22, W * 0.20], repeatRows=1)
        c_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), charcoal),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, soft_bg]),
                    ("GRID", (0, 0), (-1, -1), 0.4, border_col),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]
            )
        )
        story.append(c_tbl)
    else:
        story.append(Paragraph(NOT_COVERED, st_body))

    # A8 & A9
    _add_bullets("A8. Próximos pasos", structured.get("a8_proximos_pasos"))
    _add_bullets("A9. Recomendaciones del agente (máx. 3)", (structured.get("a9_recomendaciones_agente") or [])[:3])

    # A10 Espacio del equipo
    story.append(Paragraph("A10. Espacio del equipo (completar antes de subir a Brightspace)", st_sec))
    a10_tbl = Table(
        [
            [Paragraph("<b>¿Qué sugerencia del agente decidimos NO aceptar y por qué?</b><br/><br/>", st_td)],
            [Paragraph("<b>¿Qué cambiaremos en nuestro proyecto después de esta sesión?</b><br/><br/>", st_td)],
            [Paragraph("<b>Foto de evidencia (si la sesión inició en clase):</b> [Pegar captura / foto del equipo trabajando con el agente]", st_td)],
        ],
        colWidths=[W],
    )
    a10_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, border_col),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(a10_tbl)
    story.append(Spacer(1, 8))

    # --- PARTE B BANNER (RECOMENDACIONES PARA EL PROFESOR) ---
    sem = structured.get("b1_semaforo") or "Amarillo"
    sem_hex = {"Verde": "#15803D", "Amarillo": "#CA8A04", "Rojo": "#B91C1C"}.get(sem, "#CA8A04")
    part_b_bar = Table(
        [[
            Paragraph("PARTE B · RECOMENDACIONES PARA EL PROFESOR (B1–B8)", st_part),
            Paragraph(f"<b>SEMÁFORO: {_esc(sem.upper())}</b>", st_part),
        ]],
        colWidths=[W * 0.74, W * 0.26],
    )
    part_b_bar.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, 0), charcoal),
                ("BACKGROUND", (1, 0), (1, 0), colors.HexColor(sem_hex)),
                ("ALIGN", (1, 0), (1, 0), "CENTER"),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
            ]
        )
    )
    story.append(part_b_bar)
    story.append(Spacer(1, 4))

    # B1
    story.append(Paragraph("B1. Estado del proyecto", st_sec))
    story.append(Paragraph(f"<b>[{_esc(sem)}]</b> {_esc(structured.get('b1_resumen') or NOT_COVERED)}", st_body))

    # B2 (Formato estricto de 4 partes — Sec. 7.4)
    story.append(Paragraph("B2. Aspectos que requieren atención del profesor (formato de 4 partes)", st_sec))
    b2_items = structured.get("b2_atencion") or []
    if b2_items and isinstance(b2_items, list):
        b2_rows = [[
            Paragraph("1. Aspecto observado", st_th),
            Paragraph("2. Por qué importa", st_th),
            Paragraph("3. Qué puede hacer el profesor", st_th),
            Paragraph("4. Pregunta o actividad sugerida", st_th),
        ]]
        for item in b2_items[:4]:
            if isinstance(item, dict):
                b2_rows.append([
                    Paragraph(_esc(item.get("aspecto") or NOT_COVERED), st_td),
                    Paragraph(_esc(item.get("por_que_importa") or NOT_COVERED), st_td),
                    Paragraph(_esc(item.get("que_puede_hacer_profesor") or NOT_COVERED), st_td),
                    Paragraph(_esc(item.get("sugerencia") or NOT_COVERED), st_td),
                ])
        b2_tbl = Table(b2_rows, colWidths=[W * 0.25, W * 0.24, W * 0.25, W * 0.26], repeatRows=1)
        b2_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), charcoal),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, soft_bg]),
                    ("GRID", (0, 0), (-1, -1), 0.4, border_col),
                    ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
                    ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )
        story.append(b2_tbl)
    else:
        story.append(Paragraph(NOT_COVERED, st_body))

    # B3–B7
    _add_bullets("B3. Conceptos no comprendidos", structured.get("b3_conceptos_no_comprendidos"))
    story.append(Paragraph("B4. Desviaciones respecto al objetivo o entregable", st_sec))
    story.append(Paragraph(_esc(structured.get("b4_desviaciones") or NOT_COVERED), st_body))
    _add_bullets("B5. Contenidos a reforzar en clase", structured.get("b5_contenidos_reforzar"))
    _add_bullets("B6. Seguimiento de compromisos (ligado a A7)", structured.get("b6_seguimiento_compromisos"))

    b7 = structured.get("b7_fortalezas_y_retos") or {}
    story.append(Paragraph("B7. Fortalezas y nuevos retos", st_sec))
    if isinstance(b7, dict):
        story.append(
            Paragraph(
                f"• <b>Fortaleza:</b> {_esc(b7.get('fortaleza') or NOT_COVERED)}<br/>"
                f"• <b>Reto para elevar el nivel:</b> {_esc(b7.get('reto') or NOT_COVERED)}",
                st_body,
            )
        )
    else:
        story.append(Paragraph(_esc(str(b7) or NOT_COVERED), st_body))

    # B8 Alertas de uso
    story.append(Paragraph("B8. Alertas de uso", st_sec))
    b8 = [str(x).strip() for x in (structured.get("b8_alertas_uso") or []) if str(x).strip()]
    if b8:
        for al in b8:
            story.append(Paragraph(f"⚠ <b>{_esc(al)}</b>", st_body))
    else:
        story.append(Paragraph("Sin alertas de uso en esta sesión.", st_small))

    doc.build(story, onFirstPage=_draw_footer, onLaterPages=_draw_footer)
    return filename, out_path
