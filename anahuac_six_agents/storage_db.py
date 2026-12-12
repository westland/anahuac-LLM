"""
Base de Datos Privada de Largo Plazo en Hetzner (SQLite) para:
- Sesiones y conversaciones de los 6 agentes (con PII redactada)
- Minutas oficiales en PDF generadas (Parte A + Parte B)
- Evaluaciones de Videopitch Fase 2 (León 2.º y Alex 4.º)
- Protocolo seguro de purga de fin de semestre (Mayo 2027):
  NUNCA borra automáticamente; exige vista previa y confirmación explícita del administrador.

© J. Christopher Westland, todos los derechos reservados
"""

import json
import os
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent
PRIVATE_DB_PATH = Path(
    os.getenv("ANAHUAC_PRIVATE_DB_PATH", str(BASE_DIR / "anahuac_six_agents_private.db"))
)
PURGE_CONFIRM_PHRASE = "CONFIRMAR-PURGA-202710"


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(PRIVATE_DB_PATH), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_private_db() -> None:
    with _conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                agent_key TEXT NOT NULL,
                semester INTEGER NOT NULL,
                course_name TEXT DEFAULT '',
                session_label TEXT DEFAULT '',
                team_name TEXT NOT NULL,
                members_text TEXT DEFAULT '',
                project_name TEXT DEFAULT '',
                category TEXT DEFAULT 'Emprendimiento',
                tavus_conversation_id TEXT DEFAULT '',
                started_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                do_it_for_me_count INTEGER DEFAULT 0,
                pii_alerts_count INTEGER DEFAULT 0,
                status TEXT DEFAULT 'active'
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                source_channel TEXT DEFAULT 'web_chat',
                created_at TEXT NOT NULL,
                FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS minutas (
                minuta_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                agent_key TEXT NOT NULL,
                semester INTEGER NOT NULL,
                team_name TEXT NOT NULL,
                session_label TEXT DEFAULT '',
                filename TEXT NOT NULL,
                pdf_path TEXT NOT NULL,
                semaforo TEXT DEFAULT 'Amarillo',
                is_partial INTEGER DEFAULT 0,
                structured_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS video_evaluations (
                eval_id TEXT PRIMARY KEY,
                batch_id TEXT DEFAULT '',
                agent_key TEXT NOT NULL,
                semester INTEGER NOT NULL,
                category TEXT NOT NULL,
                team_name TEXT NOT NULL,
                members_text TEXT DEFAULT '',
                source_type TEXT DEFAULT 'mp4',
                video_ref TEXT DEFAULT '',
                duration_sec REAL DEFAULT 0.0,
                transcript_json TEXT DEFAULT '[]',
                visual_notes TEXT DEFAULT '',
                pass1_json TEXT DEFAULT '{}',
                pass2_json TEXT DEFAULT '{}',
                pass3_json TEXT DEFAULT '{}',
                final_scores_json TEXT DEFAULT '[]',
                weighted_score REAL DEFAULT 0.0,
                feedback_team TEXT DEFAULT '',
                flags_json TEXT DEFAULT '[]',
                needs_third_pass INTEGER DEFAULT 0,
                mean_pass_delta REAL DEFAULT 0.0,
                rank_in_category INTEGER DEFAULT 0,
                rank_overall INTEGER DEFAULT 0,
                proposal_status TEXT DEFAULT 'Pendiente',
                audit_sample_10pct INTEGER DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS purge_audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                purged_at TEXT NOT NULL,
                scope TEXT NOT NULL,
                admin_note TEXT DEFAULT '',
                counts_json TEXT NOT NULL
            );
            """
        )


def create_or_update_session(
    *,
    session_id: Optional[str],
    agent_key: str,
    semester: int,
    course_name: str,
    session_label: str,
    team_name: str,
    members_text: str,
    project_name: str,
    category: str,
    tavus_conversation_id: str = "",
) -> Dict[str, Any]:
    now = datetime.now().isoformat(timespec="seconds")
    sid = (session_id or "").strip() or f"ses-{agent_key}-{uuid.uuid4().hex[:10]}"
    with _conn() as conn:
        existing = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (sid,)).fetchone()
        if existing:
            conn.execute(
                """
                UPDATE sessions
                SET session_label = ?, team_name = ?, members_text = ?, project_name = ?,
                    category = ?, tavus_conversation_id = COALESCE(NULLIF(?, ''), tavus_conversation_id),
                    updated_at = ?
                WHERE session_id = ?
                """,
                (
                    session_label or existing["session_label"],
                    team_name or existing["team_name"],
                    members_text or existing["members_text"],
                    project_name or existing["project_name"],
                    category or existing["category"],
                    tavus_conversation_id,
                    now,
                    sid,
                ),
            )
        else:
            conn.execute(
                """
                INSERT INTO sessions (
                    session_id, agent_key, semester, course_name, session_label,
                    team_name, members_text, project_name, category,
                    tavus_conversation_id, started_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid,
                    agent_key,
                    int(semester),
                    course_name,
                    session_label,
                    team_name or "Equipo Anáhuac",
                    members_text or "",
                    project_name or "",
                    category or "Emprendimiento",
                    tavus_conversation_id or "",
                    now,
                    now,
                ),
            )
        row = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (sid,)).fetchone()
    return dict(row)


def get_session(session_id: str) -> Optional[Dict[str, Any]]:
    with _conn() as conn:
        row = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        return dict(row) if row else None


def get_latest_active_session_for_agent(agent_key: str) -> Optional[Dict[str, Any]]:
    with _conn() as conn:
        row = conn.execute(
            "SELECT * FROM sessions WHERE agent_key = ? ORDER BY updated_at DESC LIMIT 1",
            (agent_key,),
        ).fetchone()
        return dict(row) if row else None


def append_message(
    session_id: str,
    role: str,
    content: str,
    source_channel: str = "web_chat",
    inc_do_it_for_me: bool = False,
    inc_pii: bool = False,
) -> None:
    now = datetime.now().isoformat(timespec="seconds")
    with _conn() as conn:
        conn.execute(
            "INSERT INTO messages (session_id, role, content, source_channel, created_at) VALUES (?, ?, ?, ?, ?)",
            (session_id, role, content, source_channel, now),
        )
        conn.execute(
            """
            UPDATE sessions
            SET updated_at = ?,
                do_it_for_me_count = do_it_for_me_count + ?,
                pii_alerts_count = pii_alerts_count + ?
            WHERE session_id = ?
            """,
            (now, 1 if inc_do_it_for_me else 0, 1 if inc_pii else 0, session_id),
        )


def get_session_messages(session_id: str) -> List[Dict[str, Any]]:
    with _conn() as conn:
        rows = conn.execute(
            "SELECT id, role, content, source_channel, created_at FROM messages WHERE session_id = ? ORDER BY id ASC",
            (session_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def save_minuta_record(
    *,
    session_id: str,
    agent_key: str,
    semester: int,
    team_name: str,
    session_label: str,
    filename: str,
    pdf_path: str,
    semaforo: str,
    is_partial: bool,
    structured: Dict[str, Any],
) -> Dict[str, Any]:
    mid = f"min-{agent_key}-{uuid.uuid4().hex[:10]}"
    now = datetime.now().isoformat(timespec="seconds")
    with _conn() as conn:
        conn.execute(
            """
            INSERT INTO minutas (
                minuta_id, session_id, agent_key, semester, team_name, session_label,
                filename, pdf_path, semaforo, is_partial, structured_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                mid,
                session_id,
                agent_key,
                int(semester),
                team_name,
                session_label,
                filename,
                pdf_path,
                semaforo,
                1 if is_partial else 0,
                json.dumps(structured, ensure_ascii=False),
                now,
            ),
        )
        row = conn.execute("SELECT * FROM minutas WHERE minuta_id = ?", (mid,)).fetchone()
    return dict(row)


def get_minuta_record(minuta_id: str) -> Optional[Dict[str, Any]]:
    with _conn() as conn:
        row = conn.execute("SELECT * FROM minutas WHERE minuta_id = ?", (minuta_id,)).fetchone()
        return dict(row) if row else None


def list_minutas(agent_key: Optional[str] = None, semaforo: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
    clauses = []
    params: List[Any] = []
    if agent_key:
        clauses.append("agent_key = ?")
        params.append(agent_key)
    if semaforo:
        clauses.append("LOWER(semaforo) = LOWER(?)")
        params.append(semaforo)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with _conn() as conn:
        rows = conn.execute(
            f"SELECT minuta_id, session_id, agent_key, semester, team_name, session_label, filename, semaforo, is_partial, created_at "
            f"FROM minutas {where} ORDER BY created_at DESC LIMIT ?",
            params + [limit],
        ).fetchall()
        return [dict(r) for r in rows]


def list_sessions(agent_key: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
    with _conn() as conn:
        if agent_key:
            rows = conn.execute(
                """
                SELECT s.*, (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.session_id) AS msg_count
                FROM sessions s WHERE s.agent_key = ? ORDER BY s.updated_at DESC LIMIT ?
                """,
                (agent_key, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT s.*, (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.session_id) AS msg_count
                FROM sessions s ORDER BY s.updated_at DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]


def save_video_evaluation(record: Dict[str, Any]) -> Dict[str, Any]:
    eval_id = record.get("eval_id") or f"vid-{record['agent_key']}-{uuid.uuid4().hex[:10]}"
    now = datetime.now().isoformat(timespec="seconds")
    with _conn() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO video_evaluations (
                eval_id, batch_id, agent_key, semester, category, team_name, members_text,
                source_type, video_ref, duration_sec, transcript_json, visual_notes,
                pass1_json, pass2_json, pass3_json, final_scores_json, weighted_score,
                feedback_team, flags_json, needs_third_pass, mean_pass_delta,
                rank_in_category, rank_overall, proposal_status, audit_sample_10pct, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                eval_id,
                record.get("batch_id", ""),
                record["agent_key"],
                int(record["semester"]),
                record["category"],
                record["team_name"],
                record.get("members_text", ""),
                record.get("source_type", "mp4"),
                record.get("video_ref", ""),
                float(record.get("duration_sec") or 0.0),
                json.dumps(record.get("transcript", []), ensure_ascii=False),
                record.get("visual_notes", ""),
                json.dumps(record.get("pass1", {}), ensure_ascii=False),
                json.dumps(record.get("pass2", {}), ensure_ascii=False),
                json.dumps(record.get("pass3", {}), ensure_ascii=False),
                json.dumps(record.get("final_scores", []), ensure_ascii=False),
                float(record.get("weighted_score") or 0.0),
                record.get("feedback_team", ""),
                json.dumps(record.get("flags", []), ensure_ascii=False),
                1 if record.get("needs_third_pass") else 0,
                float(record.get("mean_pass_delta") or 0.0),
                int(record.get("rank_in_category") or 0),
                int(record.get("rank_overall") or 0),
                record.get("proposal_status", "Pendiente"),
                1 if record.get("audit_sample_10pct") else 0,
                record.get("created_at") or now,
            ),
        )
        row = conn.execute("SELECT * FROM video_evaluations WHERE eval_id = ?", (eval_id,)).fetchone()
    return _hydrate_video_row(dict(row))


def _hydrate_video_row(row: Dict[str, Any]) -> Dict[str, Any]:
    for jf, key in (
        ("transcript_json", "transcript"),
        ("pass1_json", "pass1"),
        ("pass2_json", "pass2"),
        ("pass3_json", "pass3"),
        ("final_scores_json", "final_scores"),
        ("flags_json", "flags"),
    ):
        try:
            row[key] = json.loads(row.get(jf) or "[]")
        except Exception:
            row[key] = []
    row["needs_third_pass"] = bool(row.get("needs_third_pass"))
    row["audit_sample_10pct"] = bool(row.get("audit_sample_10pct"))
    return row


def list_video_evaluations(agent_key: Optional[str] = None, semester: Optional[int] = None) -> List[Dict[str, Any]]:
    clauses = []
    params: List[Any] = []
    if agent_key:
        clauses.append("agent_key = ?")
        params.append(agent_key)
    if semester:
        clauses.append("semester = ?")
        params.append(int(semester))
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with _conn() as conn:
        rows = conn.execute(
            f"SELECT * FROM video_evaluations {where} ORDER BY weighted_score DESC, created_at DESC",
            params,
        ).fetchall()
    return [_hydrate_video_row(dict(r)) for r in rows]


def update_video_rankings_in_db(ranked_records: List[Dict[str, Any]]) -> None:
    with _conn() as conn:
        for r in ranked_records:
            conn.execute(
                """
                UPDATE video_evaluations
                SET rank_in_category = ?, rank_overall = ?, proposal_status = ?,
                    audit_sample_10pct = ?, flags_json = ?
                WHERE eval_id = ?
                """,
                (
                    int(r.get("rank_in_category") or 0),
                    int(r.get("rank_overall") or 0),
                    r.get("proposal_status", "Pendiente"),
                    1 if r.get("audit_sample_10pct") else 0,
                    json.dumps(r.get("flags", []), ensure_ascii=False),
                    r["eval_id"],
                ),
            )


def get_storage_summary() -> Dict[str, Any]:
    with _conn() as conn:
        counts = {
            "sessions": int(conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]),
            "messages": int(conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]),
            "minutas": int(conn.execute("SELECT COUNT(*) FROM minutas").fetchone()[0]),
            "video_evaluations": int(conn.execute("SELECT COUNT(*) FROM video_evaluations").fetchone()[0]),
            "minutas_rojo": int(conn.execute("SELECT COUNT(*) FROM minutas WHERE LOWER(semaforo)='rojo'").fetchone()[0]),
            "minutas_amarillo": int(conn.execute("SELECT COUNT(*) FROM minutas WHERE LOWER(semaforo)='amarillo'").fetchone()[0]),
            "minutas_verde": int(conn.execute("SELECT COUNT(*) FROM minutas WHERE LOWER(semaforo)='verde'").fetchone()[0]),
        }
        logs = [
            dict(r)
            for r in conn.execute("SELECT * FROM purge_audit_log ORDER BY id DESC LIMIT 10").fetchall()
        ]
    return {
        "db_path": str(PRIVATE_DB_PATH),
        "counts": counts,
        "retention_policy": (
            "Almacenamiento privado de largo plazo en Hetzner para revisión docente/coordinación. "
            "Purga de fin de semestre (Mayo 2027) únicamente bajo solicitud y confirmación explícita del administrador."
        ),
        "purge_confirm_phrase": PURGE_CONFIRM_PHRASE,
        "purge_audit_log": logs,
    }


def execute_confirmed_purge(scope: str = "all", admin_note: str = "") -> Dict[str, Any]:
    """Ejecuta borrado únicamente después de validación de PIN + frase de confirmación explícita."""
    before = get_storage_summary()["counts"]
    deleted_pdfs = 0
    with _conn() as conn:
        if scope in ("all", "sessions_and_minutas"):
            pdf_rows = conn.execute("SELECT pdf_path FROM minutas").fetchall()
            for r in pdf_rows:
                p = Path(r["pdf_path"])
                if p.exists():
                    try:
                        p.unlink()
                        deleted_pdfs += 1
                    except Exception:
                        pass
            conn.execute("DELETE FROM minutas")
            conn.execute("DELETE FROM messages")
            conn.execute("DELETE FROM sessions")
        if scope in ("all", "video_evaluations"):
            conn.execute("DELETE FROM video_evaluations")
        conn.execute(
            "INSERT INTO purge_audit_log (purged_at, scope, admin_note, counts_json) VALUES (?, ?, ?, ?)",
            (
                datetime.now().isoformat(timespec="seconds"),
                scope,
                admin_note or "Purga de fin de semestre confirmada explícitamente",
                json.dumps({"before": before, "deleted_pdfs": deleted_pdfs}, ensure_ascii=False),
            ),
        )
    return {"purged": True, "scope": scope, "deleted_before_counts": before, "deleted_pdfs": deleted_pdfs}


init_private_db()
