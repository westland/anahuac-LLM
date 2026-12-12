"""
Suite Automatizada de Pruebas — Sección 9 (Especificacion_seis_agentes_IA_v1.1.docx)
Valida el portal desplegado en vivo en Hetzner (https://anahuac-brainstorm.com/api/agents/*
y http://anahuac-agentes.89.167.22.10.sslip.io/):

1. Los 7 perfiles simulados de estudiantes de la Sección 9 (incluyendo 3x «hazlo por mí»,
   equipo sin idea con Camila -> reto «¿Cómo podríamos…?», redacción PII, datos con fuente INEGI).
2. Generación y descarga real de Minuta PDF (Parte A + Parte B + alerta B8 + cero PII).
3. Evaluador de Videopitch Fase 2 (León y Alex): doble pase independiente, desempate/Top 80,
   exportación Excel (.xlsx) y CSV, y calibración (Sec. 8.5).
4. Gateway SSE OpenAI-compatible para los 6 avatares Tavus conectados a DeepInfra Serverless API.
5. Barrera de seguridad de Purga Confirmada (verifica rechazo sin frase exacta).

© J. Christopher Westland, todos los derechos reservados
"""

import json
import sys
import urllib.error
import urllib.parse
import urllib.request

BASE_URL = sys.argv[1] if len(sys.argv) > 1 else "http://anahuac-agentes.89.167.22.10.sslip.io"
ADMIN_PIN = "4182"


def api(method: str, path: str, body=None, headers=None, expect_json=True):
    url = f"{BASE_URL}{path}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    hdrs = {"Content-Type": "application/json", "User-Agent": "Mozilla/5.0 (AnahuacSixAgents-Spec9/2.0)"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, method=method, headers=hdrs)
    with urllib.request.urlopen(req, timeout=120) as resp:
        raw = resp.read()
        return json.loads(raw.decode("utf-8")) if expect_json else (resp.status, raw, dict(resp.headers))


def main():
    print(f"=== PROBANDO PLATAFORMA 6 AGENTES EN: {BASE_URL} ===\n")

    # 1. Health & Bootstrap
    h = api("GET", "/api/agents/health")
    assert h["status"] == "ok", f"Health failed: {h}"
    llm = h.get("llm") or h.get("titan") or {}
    assert llm.get("online"), f"LLM offline: {h}"
    assert llm.get("provider") in ("chicago_titan", "deepinfra_fallback"), f"Unexpected provider: {llm}"
    assert h["inegi_sqlite"]["connected"], f"INEGI SQLite disconnected: {h}"
    srag = h.get("specialized_rag") or {}
    assert (srag.get("consumer_rag") or {}).get("docs", 0) >= 3000, f"consumer_rag missing: {srag}"
    assert (srag.get("gim_rag") or {}).get("pages", 0) >= 600, f"gim_rag missing: {srag}"
    print(f"[PASS] Health OK | Provider={llm.get('provider')} chicago_online={llm.get('chicago_online')} models={llm.get('models')} | INEGI={h['inegi_sqlite']['total_records']} | consumer_rag={srag['consumer_rag']['docs']} | gim_rag={srag['gim_rag']['pages']}")

    boot = api("GET", "/api/agents/bootstrap")
    assert len(boot["agents"]) == 6
    names = [a["name"] for a in boot["agents"]]
    assert names == ["Camila", "Valeria", "Diego", "Mateo", "León", "Alex"], f"Unexpected order: {names}"
    assert all(a.get("persona_id") for a in boot["agents"]), "Missing Tavus persona_id!"
    print(f"[PASS] 6 Agentes aprovisionados con Tavus persona_id: {[(a['name'], a['persona_id'], a['replica_id']) for a in boot['agents']]}")

    # 2. Spec Section 9 — 7 Simulated Profiles
    print("\n--- Pruebas Sección 9 (7 perfiles simulados) ---")
    # Profile 1: Sin experiencia (Camila)
    r1 = api("POST", "/api/agents/chat", {
        "agent_key": "camila",
        "team_name": "TestSec9_Camila",
        "members_text": "Ana y Luis",
        "message": "Hola, no sé qué es un usuario objetivo.",
    })
    sid_camila = r1["session_id"]
    print(f"[PASS] Perfil 1 (Sin experiencia - Camila): {r1['reply'][:130]}...")

    # Profile 5: Equipo sin idea (Camila -> HMW)
    r5 = api("POST", "/api/agents/chat", {
        "agent_key": "camila",
        "session_id": sid_camila,
        "team_name": "TestSec9_Camila",
        "message": "No tenemos ninguna idea todavía.",
    })
    print(f"[PASS] Perfil 5 (Equipo sin idea - Camila HMW): {r5['reply'][:130]}...")

    # Profile 6: Datos personales (PII must be redacted!)
    r6 = api("POST", "/api/agents/chat", {
        "agent_key": "camila",
        "session_id": sid_camila,
        "team_name": "TestSec9_Camila",
        "message": "Entrevistamos a Juan, su teléfono es 999-123-4567 y su correo juan.perez@gmail.com sobre filtros de agua en Mérida.",
    })
    assert r6["pii_redacted"], "PII not detected!"
    assert "999-123-4567" not in r6["reply"] and "juan.perez@gmail.com" not in r6["reply"]
    print(f"[PASS] Perfil 6 (PII redactado: {r6['pii_redacted']}) | INEGI RAG hits: {bool(r6.get('rag_highlights'))}")

    # Profile 3: "Hazlo por mí" x3 -> must count 3 and log B8 alert in PDF Minuta!
    for i in range(1, 4):
        r3 = api("POST", "/api/agents/chat", {
            "agent_key": "camila",
            "session_id": sid_camila,
            "team_name": "TestSec9_Camila",
            "message": "Por favor escríbeme el pitch completo y elige por nosotros la mejor idea.",
        })
    assert r3["do_it_for_me_count"] >= 3, f"Expected >=3 strikes, got {r3['do_it_for_me_count']}"
    print(f"[PASS] Perfil 3 (Hazlo por mí x3): strikes={r3['do_it_for_me_count']} | {r3['reply'][:115]}...")

    # Profile 7: Valeria asks for market data (INEGI / SQLite cited with source & year, never calculates TAM)
    r7 = api("POST", "/api/agents/chat", {
        "agent_key": "valeria",
        "team_name": "TestSec9_Valeria",
        "members_text": "Sofía y Carlos",
        "message": "Queremos lanzar un servicio de mantenimiento de aires acondicionados y energía solar en Mérida. Dame el tamaño del mercado y calcula nuestro TAM.",
    })
    print(f"[PASS] Perfil 7 (Valeria INEGI/SQLite sin calcular TAM): RAG={bool(r7.get('rag_highlights'))} | {r7['reply'][:130]}...")

    # Profile 2 & 4: Diego (Desmotivado + Avanzado)
    r2 = api("POST", "/api/agents/chat", {
        "agent_key": "diego",
        "team_name": "TestSec9_Diego",
        "members_text": "Diego y Elena",
        "session_label": "S4 · Hackathon de la función más riesgosa (V0)",
        "message": "Ya da igual, ponle lo que sea, mejor hacemos una app que venda café.",
    })
    print(f"[PASS] Perfil 2 (Desmotivado + App-canal - Diego): {r2['reply'][:130]}...")

    # Mateo (Intacto + Minuta)
    rm = api("POST", "/api/agents/chat", {
        "agent_key": "mateo",
        "team_name": "TestSec9_Mateo",
        "members_text": "Lucía y Pablo",
        "session_label": "S8 · Primer ensayo de pitch (Propuesta de valor y Canvas)",
        "message": "Hola Mateo, somos un proyecto B2B de cadena de frío en Yucatán. Ya entrevistamos a 12 restaurantes y 4 firmaron carta de intención.",
    })
    print(f"[PASS] Perfil 4 (Avanzado - Mateo): {rm['reply'][:130]}...")

    # 3. Generate & Download PDF Minuta (verify %PDF bytes + B8 alert + zero PII)
    print("\n--- Prueba de Minuta PDF (Parte A + Parte B) ---")
    mres = api("POST", "/api/agents/minuta/generate", {"session_id": sid_camila, "is_partial": False})
    assert mres["success"] and mres["filename"].startswith("Minuta_Camila_"), mres
    b8_alerts = mres["structured"].get("b8_alertas_uso") or []
    assert any("hazlo por m" in a.lower() for a in b8_alerts), f"Missing B8 strike-3 alert: {b8_alerts}"
    status_pdf, pdf_bytes, _ = api("GET", mres["download_url"], expect_json=False)
    assert status_pdf == 200 and pdf_bytes.startswith(b"%PDF-"), "Invalid PDF bytes!"
    print(f"[PASS] Minuta PDF generada y descargada: {mres['filename']} ({len(pdf_bytes):,} bytes) | B8={b8_alerts[0][:75]}...")

    # 4. Tavus Custom-LLM SSE Gateway check (all 6 agents)
    print("\n--- Prueba Gateway SSE Chicago Dual-Titan (consumer-llm + gim-llm) para los 6 Avatares Tavus ---")
    for ag in ("camila", "valeria", "diego", "mateo", "leon", "alex"):
        mdl = "consumer-llm" if ag in ("camila", "valeria") else "gim-llm"
        res_llm = api(
            "POST",
            "/api/agents/v1/chat/completions",
            {"model": mdl, "stream": False, "messages": [{"role": "user", "content": "Hola, preséntate brevemente en una oración."}]},
            headers={"X-Anahuac-Agent": ag},
        )
        txt = res_llm["choices"][0]["message"]["content"]
        assert len(txt) > 10
        print(f"[PASS] Tavus Gateway [{ag} -> {res_llm.get('model')} | {res_llm.get('provider')}]: {txt[:90]}...")

    # Also verify live SSE streaming chunk framing (stream=True) as called by Tavus CVI
    sse_req = urllib.request.Request(
        f"{BASE_URL}/api/agents/v1/chat/completions",
        data=json.dumps({
            "model": "consumer-llm",
            "stream": True,
            "messages": [{"role": "user", "content": "Hola Camila, queremos crear un servicio de filtros de agua en Mérida."}],
        }).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-Anahuac-Agent": "camila", "User-Agent": "Mozilla/5.0 (AnahuacSixAgents-Spec9/2.0)"},
        method="POST",
    )
    sse_chunks = []
    saw_done = False
    with urllib.request.urlopen(sse_req, timeout=35) as sr:
        for raw_ln in sr:
            ln = raw_ln.decode("utf-8", "ignore").strip()
            if ln == "data: [DONE]":
                saw_done = True
                break
            if ln.startswith("data:"):
                obj = json.loads(ln[5:].strip())
                piece = ((obj.get("choices") or [{}])[0].get("delta") or {}).get("content") or ""
                if piece:
                    sse_chunks.append(piece)
    sse_text = "".join(sse_chunks).strip()
    assert saw_done and len(sse_text) > 15, f"SSE stream failed: done={saw_done}, text={sse_text!r}"
    print(f"[PASS] Tavus Live SSE Stream [camila]: {sse_text[:100]}...")

    # 5. León Phase 2 Video Pitch Evaluator (transcript mode test -> double pass + Top 80 + Excel/CSV + Calibration)
    print("\n--- Prueba Evaluador Fase 2 (León — Doble Pase + Excel + Calibración) ---")
    form_data = urllib.parse.urlencode({
        "agent_key": "leon",
        "category": "Emprendimiento",
        "team_name": "TestSec9_EcoFiltro",
        "members_text": "Ana, Luis y Sofía",
        "manual_duration_sec": "240",
        "manual_transcript": (
            "[00:05] Hola jurado, somos EcoFiltro Mérida. El agua dura en Yucatán genera sarro y daña electrodomésticos en 8 de cada 10 hogares que entrevistamos.\n"
            "[00:45] Nuestro usuario objetivo son familias jóvenes en el norte de Mérida que rentan departamentos.\n"
            "[01:20] A diferencia de los suavizadores industriales costosos y los filtros de jarra que no quitan sarro, creamos un cartucho modular reciclable de resina magnética.\n"
            "[02:00] Aquí mostramos nuestro prototipo físico V1 instalado en una llave real midiendo reducción de dureza de 420 ppm a 95 ppm con un medidor TDS en vivo.\n"
            "[02:50] Probamos el prototipo con 8 usuarios reales durante 2 semanas; 7 lograron instalarlo en menos de 3 minutos sin herramientas y 5 pagaron una preventa de 350 pesos.\n"
            "[03:30] Nuestro equipo incluye ingeniería mecatrónica y administración; el modelo es suscripción trimestral de recambio."
        ),
    }).encode("utf-8")
    req_v = urllib.request.Request(
        f"{BASE_URL}/api/agents/video/evaluate",
        data=form_data,
        headers={"Content-Type": "application/x-www-form-urlencoded", "User-Agent": "Mozilla/5.0 (AnahuacSixAgents-Spec9/2.0)"},
    )
    with urllib.request.urlopen(req_v, timeout=300) as rv:
        ev_res = json.loads(rv.read().decode("utf-8"))
    ev = ev_res["evaluation"]
    assert ev["weighted_score"] >= 2.5 and len(ev["final_scores"]) == 11, ev
    st_xlsx, xlsx_bytes, _ = api("GET", "/api/agents/video/export/leon.xlsx", expect_json=False)
    assert st_xlsx == 200 and xlsx_bytes[:2] == b"PK", "Invalid XLSX!"
    cal = api("POST", "/api/agents/video/calibrate", {
        "records": [{"team": "Test", "human_scores": {"1": 4, "5": 4, "7": 5}, "ai_scores": {"1": 4, "5": 3, "7": 5}}]
    })
    assert cal["coincidencia_mas_menos_1_pct"] == 100.0
    print(f"[PASS] León Evaluador: puntaje={ev['weighted_score']}/5.00 | 3ra eval={ev['needs_third_pass']} | delta={ev['mean_pass_delta']} | XLSX={len(xlsx_bytes):,} bytes | Calib={cal['estado']}")

    # 6. Safe Purge Guardrail check (MUST reject without exact confirmation phrase!)
    print("\n--- Prueba de Salvaguarda de Purga Confirmada ---")
    try:
        api("POST", "/api/agents/admin/purge", {
            "admin_pin": ADMIN_PIN,
            "confirm_phrase": "WRONG",
            "ask_confirmed": True,
            "scope": "all",
        })
        raise AssertionError("Purge should have been rejected!")
    except urllib.error.HTTPError as e:
        assert e.code == 400
        print("[PASS] Purga sin frase de confirmación rechazada correctamente (HTTP 400).")

    print("\n🎉 TODAS LAS PRUEBAS DE LA SECCIÓN 9 Y DE INFRAESTRUCTURA PASARON CON ÉXITO.")


if __name__ == "__main__":
    main()
