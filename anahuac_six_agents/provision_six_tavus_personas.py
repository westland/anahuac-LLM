"""
Aprovisionamiento Programático de los 6 Avatares Tavus Custom-LLM en Español
para Universidad Anáhuac Mayab (https://anahuac-agentes.com/).

Conecta las 6 réplicas de stock confirmadas a DeepInfra Serverless API
(Qwen/Qwen2.5-72B-Instruct) a través del gateway SSE en Hetzner
(manteniendo en vivo INEGI/SQLite RAG, redacción PII y Minutas PDF, con cero
dependencia del servidor en Chicago), y aplica FastSync (perception_model="off",
sparrow-2, tts_emotion_control=False).

Guardrail de aislamiento: NUNCA modifica ni elimina personas de otros portales
(anahuac-innovation.com, pulse-mexico.com, anahuac-brainstorm.com, COMEXUS, GIM, SEM).

© J. Christopher Westland, todos los derechos reservados
"""

import json
import sys
import urllib.error
import urllib.request
from typing import Any, Dict, List

from agents_config import (
    AGENT_ORDER,
    PUBLIC_LLM_GATEWAY_URL,
    TAVUS_API_BASE,
    TAVUS_API_KEY,
    get_agent_chicago_model,
    load_agents_config,
    save_agents_config,
)

PROTECTED_OTHER_PERSONAS = {
    "pd0f8ef69aaf",  # Mateo (anahuac-innovation.com)
    "p2f0e8a584be",  # Luna (anahuac-innovation.com)
    "pa2254da5c1a",  # Mateo (pulse-mexico / anahuac-brainstorm)
    "pb4b3d9ed477",  # Luna (pulse-mexico / anahuac-brainstorm)
    "pc7782291e99",  # Camila (COMEXUS Presentation)
    "p720cdc51fce", "p616a8915cf4", "p045feed2335", "p784f96a4fd8", "p5a3a05fd012", "p12fb836f7af",  # GIM
    "pc6cf15bc340", "p7544e15458b", "pa78c82fff66", "p3acffd2841a", "pe8a3d163cb8", "pf8b101f7804",  # SEM
}


def _tavus_req(method: str, path: str, payload: Any = None) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        f"{TAVUS_API_BASE}{path}",
        data=data,
        method=method,
        headers={
            "x-api-key": TAVUS_API_KEY,
            "Content-Type": "application/json",
            "User-Agent": "AnahuacSixAgents/2.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            raw = resp.read().decode("utf-8", errors="replace").strip()
            return json.loads(raw) if raw else {"ok": True}
    except urllib.error.HTTPError as e:
        if e.code == 304:
            return {"ok": True, "not_modified": True}
        raise


def build_persona_layers(agent: Dict[str, Any]) -> Dict[str, Any]:
    tts_layer: Dict[str, Any] = {
        "tts_engine": "tavus-auto",
        "tts_emotion_control": False,
    }
    if agent.get("voice_id"):
        tts_layer["voice_id"] = agent["voice_id"]

    return {
        "perception": {
            "perception_model": "off",
        },
        "llm": {
            "model": get_agent_chicago_model(agent["key"], voice_mode=True),
            "base_url": PUBLIC_LLM_GATEWAY_URL,
            "api_key": "anahuac-chicago-6agents-key",
            "headers": {
                "X-Anahuac-Agent": agent["key"],
            },
            "extra_body": {
                "agent": agent["key"],
                "max_tokens": 95,
            },
            "speculative_inference": False,
        },
        "tts": tts_layer,
        "stt": {
            "stt_engine": "tavus-auto",
            "participant_interrupt_sensitivity": "medium",
        },
        "conversational_flow": {
            "turn_detection_model": "sparrow-2",
            "turn_taking_patience": "low",
            "replica_interruptibility": "medium",
            "voice_isolation": "near",
            "idle_engagement": "off",
        },
    }


def build_persona_payload(agent: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "persona_name": f"Anahuac 202710 — {agent['name']} ({agent['semester']}o {agent['function_type'].title()})",
        "pipeline_mode": "full",
        "default_replica_id": agent["replica_id"],
        "system_prompt": agent["system_prompt"][:3800],
        "context": (
            f"Agente oficial {agent['name']} de la Universidad Anáhuac Mayab "
            f"({agent['course_name']}). Habla EXCLUSIVAMENTE en español."
        ),
        "layers": build_persona_layers(agent),
    }


def patch_persona_fastsync(pid: str, agent: Dict[str, Any]) -> None:
    if pid in PROTECTED_OTHER_PERSONAS:
        raise RuntimeError(f"Guardrail bloqueó modificación de persona protegida: {pid}")
    layers = build_persona_layers(agent)
    patch_ops: List[Dict[str, Any]] = [
        {"op": "replace", "path": "/layers/llm", "value": layers["llm"]},
        {"op": "replace", "path": "/layers/perception/perception_model", "value": "off"},
        {"op": "replace", "path": "/layers/tts/tts_emotion_control", "value": False},
        {"op": "replace", "path": "/layers/conversational_flow/turn_taking_patience", "value": "low"},
        {"op": "replace", "path": "/layers/conversational_flow/idle_engagement", "value": "off"},
    ]
    _tavus_req("PATCH", f"/personas/{pid}", patch_ops)


def provision_all(force_recreate: bool = False, update_existing: bool = False) -> Dict[str, Dict[str, Any]]:
    cfg = load_agents_config()
    existing_by_name = {}
    try:
        listed = _tavus_req("GET", "/personas?limit=100").get("data", [])
        for p in listed:
            existing_by_name[p.get("persona_name", "")] = p
    except Exception as exc:
        print(f"[WARN] Could not list existing personas: {exc}")

    for key in AGENT_ORDER:
        agent = cfg[key]
        payload = build_persona_payload(agent)
        pname = payload["persona_name"]

        pid = agent.get("persona_id") or ""
        if not pid and pname in existing_by_name and not force_recreate:
            pid = existing_by_name[pname].get("persona_id", "")

        if pid in PROTECTED_OTHER_PERSONAS:
            print(f"[GUARD] Skipping protected persona {pid} for {agent['name']}")
            continue

        if pid and not force_recreate:
            # Verify still exists
            try:
                chk = _tavus_req("GET", f"/personas/{pid}")
                if chk.get("persona_id"):
                    if update_existing:
                        patch_persona_fastsync(pid, agent)
                        print(f"[PATCHED] {agent['name']}: persona_id={pid} -> voice_model={get_agent_chicago_model(agent['key'], voice_mode=True)} | patience=low | perception=off | tts_emotion=False | gw={PUBLIC_LLM_GATEWAY_URL}")
                    else:
                        print(f"[OK] Reusing {agent['name']}: persona_id={pid} | replica={agent['replica_id']} ({agent['replica_stock_name']})")
                    agent["persona_id"] = pid
                    continue
            except Exception as exc:
                print(f"[WARN] Existing persona {pid} check/patch failed ({exc})")
                if update_existing:
                    raise
                pid = ""

        try:
            created = _tavus_req("POST", "/personas", payload)
            new_pid = created.get("persona_id", "")
            agent["persona_id"] = new_pid
            print(f"[CREATED] {agent['name']}: persona_id={new_pid} | replica={agent['replica_id']} ({agent['replica_stock_name']}) -> {PUBLIC_LLM_GATEWAY_URL}")
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", "ignore")
            print(f"[ERROR] Creating {agent['name']} ({e.code}): {err_body}")
        except Exception as exc:
            print(f"[ERROR] Creating {agent['name']}: {exc}")

    save_agents_config(cfg)
    print(f"\nSaved 6-agent persona configuration -> six_agents_avatar_config.json")
    return cfg


if __name__ == "__main__":
    update_flag = "--update" in sys.argv
    recreate_flag = "--recreate" in sys.argv
    provision_all(force_recreate=recreate_flag, update_existing=update_flag)
