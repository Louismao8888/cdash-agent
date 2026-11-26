"""Persistent agent state in SQLite (data/agent.db): what the agent found, what people decided, what it cost.

Tables
    incidents        grouped new failures (one row per incident id) with status and conclusion
    transitions      PASSED->FAILED transitions, linked to an incident
    investigations   cached evidence bundles, keyed by the commit ranges they cover
    notes            long-term memory: facts the user or the agent asked to remember
    sessions         one row per REPL session, with the compacted conversation summary
    decisions        human decisions (approve/reject/explain/dismiss) with reason
    pending_actions  write actions proposed by the model, waiting for a human /approve
    llm_usage        one row per LLM call: provider, role, model, tokens, cost (estimated or reported), question tag
    http_cache       GitHub API responses (ETag-validated)
"""

from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

from snapshot import DATA_DIR

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS incidents (
    id TEXT PRIMARY KEY, first_day TEXT, last_day TEXT, site TEXT, build TEXT, kind TEXT,
    ranges TEXT, n_tests INTEGER, status TEXT DEFAULT 'open', title TEXT, conclusion TEXT,
    data TEXT, created_at TEXT, updated_at TEXT);
CREATE TABLE IF NOT EXISTS transitions (
    id TEXT PRIMARY KEY, day TEXT, site TEXT, build TEXT, test TEXT, kind TEXT, incident_id TEXT,
    data TEXT, created_at TEXT);
CREATE INDEX IF NOT EXISTS transitions_incident ON transitions(incident_id);
CREATE TABLE IF NOT EXISTS investigations (range_key TEXT PRIMARY KEY, data TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT, scope TEXT, ref TEXT, text TEXT, author TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, started_at TEXT, ended_at TEXT, summary TEXT, profile TEXT);
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, incident_id TEXT, action_id INTEGER, decision TEXT, reason TEXT,
    by TEXT, at TEXT);
CREATE TABLE IF NOT EXISTS pending_actions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, tool TEXT, args TEXT, preview TEXT, status TEXT DEFAULT 'pending',
    session_id INTEGER, created_at TEXT, decided_at TEXT, result TEXT);
CREATE TABLE IF NOT EXISTS llm_usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, session_id INTEGER, role TEXT, model TEXT,
    prompt INTEGER, completion INTEGER, cached INTEGER, cache_write INTEGER, reasoning INTEGER, cost REAL,
    provider TEXT, estimated INTEGER DEFAULT 0, question TEXT);
CREATE TABLE IF NOT EXISTS http_cache (url TEXT PRIMARY KEY, etag TEXT, body TEXT, fetched_at REAL);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path else DATA_DIR / "agent.db"
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self._migrate()
        self.db.execute("INSERT OR IGNORE INTO meta VALUES ('schema_version', '1')")
        self.db.commit()

    def _migrate(self) -> None:
        cols = {t: {r["name"] for r in self.db.execute(f"PRAGMA table_info({t})")}
                for t in ("sessions", "incidents", "llm_usage")}
        if "evidence_version" not in cols["sessions"]:
            self.db.execute("ALTER TABLE sessions ADD COLUMN evidence_version TEXT")
        if "conclusion_version" not in cols["incidents"]:
            self.db.execute("ALTER TABLE incidents ADD COLUMN conclusion_version TEXT")
        for col, decl in (("provider", "TEXT"), ("estimated", "INTEGER DEFAULT 0"), ("question", "TEXT")):
            if col not in cols["llm_usage"]:
                self.db.execute(f"ALTER TABLE llm_usage ADD COLUMN {col} {decl}")
        # Rows from before providers existed: OpenRouter ids have a vendor prefix, Stanford ids do not.
        self.db.execute("UPDATE llm_usage SET provider = CASE WHEN model LIKE '%/%' THEN 'openrouter' "
                        "ELSE 'stanford' END WHERE provider IS NULL")
        self.db.execute("UPDATE llm_usage SET estimated = 1 WHERE provider = 'stanford' AND estimated IS NOT 1")
        self.db.commit()

    def _q(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        return self.db.execute(sql, args).fetchall()

    def _x(self, sql: str, args: tuple = ()) -> int:
        cur = self.db.execute(sql, args)
        self.db.commit()
        return cur.lastrowid

    # ---- incidents / transitions ----------------------------------------------------

    def upsert_incident(self, inc: dict) -> None:
        """Insert or refresh an incident found by a scan. Keeps status/conclusion set earlier."""
        row = self._q("SELECT status, conclusion, first_day FROM incidents WHERE id=?", (inc["id"],))
        data = json.dumps(inc)
        if row:
            self._x("UPDATE incidents SET last_day=?, n_tests=?, title=?, data=?, updated_at=? WHERE id=?",
                    (max(inc["day"], row[0]["first_day"]), inc["n_tests"], inc["title"], data, now_iso(), inc["id"]))
        else:
            self._x("INSERT INTO incidents (id, first_day, last_day, site, build, kind, ranges, n_tests, status, "
                    "title, conclusion, data, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (inc["id"], inc["day"], inc["day"], inc["site"], inc["build"], inc["kind"],
                     json.dumps(inc["ranges"]), inc["n_tests"], "open", inc["title"], None, data, now_iso(), now_iso()))
        for t in inc["transitions"]:
            self._x("INSERT OR REPLACE INTO transitions VALUES (?,?,?,?,?,?,?,?,?)",
                    (t["id"], t["day"], t["key"][0], t["key"][1], t["key"][2], t["kind"], inc["id"], json.dumps(t),
                     now_iso()))

    def incident(self, incident_id: str) -> dict | None:
        rows = self._q("SELECT * FROM incidents WHERE id=?", (incident_id,))
        if not rows:
            return None
        r = rows[0]
        inc = json.loads(r["data"])
        inc.update(status=r["status"], conclusion=r["conclusion"], first_day=r["first_day"], last_day=r["last_day"])
        return inc

    def incidents(self, status: str | None = None, limit: int = 50) -> list[dict]:
        sql = ("SELECT id, first_day, last_day, site, build, kind, n_tests, status, title, conclusion, "
               "conclusion_version FROM incidents")
        args: tuple = ()
        if status and status != "all":
            sql += " WHERE status=?"
            args = (status,)
        sql += " ORDER BY first_day DESC, id LIMIT ?"
        return [dict(r) for r in self._q(sql, args + (limit,))]

    def set_incident_status(self, incident_id: str, status: str, conclusion: str | None = None,
                            by: str = "agent", reason: str = "", version: str | None = None) -> bool:
        if not self._q("SELECT 1 FROM incidents WHERE id=?", (incident_id,)):
            return False
        if conclusion is not None:
            self._x("UPDATE incidents SET status=?, conclusion=?, conclusion_version=?, updated_at=? WHERE id=?",
                    (status, conclusion, version, now_iso(), incident_id))
        else:
            self._x("UPDATE incidents SET status=?, updated_at=? WHERE id=?", (status, now_iso(), incident_id))
        self._x("INSERT INTO decisions (incident_id, action_id, decision, reason, by, at) VALUES (?,?,?,?,?,?)",
                (incident_id, None, status, reason or (conclusion or ""), by, now_iso()))
        return True

    def transition(self, transition_id: str) -> dict | None:
        rows = self._q("SELECT data, incident_id FROM transitions WHERE id=?", (transition_id,))
        if not rows:
            return None
        t = json.loads(rows[0]["data"])
        t["incident_id"] = rows[0]["incident_id"]
        return t

    # ---- investigations ---------------------------------------------------------------

    def get_investigation(self, range_key: str) -> dict | None:
        rows = self._q("SELECT data FROM investigations WHERE range_key=?", (range_key,))
        return json.loads(rows[0]["data"]) if rows else None

    def put_investigation(self, range_key: str, data: dict) -> None:
        self._x("INSERT OR REPLACE INTO investigations VALUES (?,?,?)", (range_key, json.dumps(data), now_iso()))

    # ---- memory -----------------------------------------------------------------------

    def add_note(self, text: str, scope: str = "general", ref: str | None = None, author: str = "user") -> int:
        return self._x("INSERT INTO notes (scope, ref, text, author, created_at) VALUES (?,?,?,?,?)",
                       (scope, ref, text, author, now_iso()))

    def notes(self, query: str | None = None, scope: str | None = None, limit: int = 20) -> list[dict]:
        sql, args = "SELECT * FROM notes WHERE 1=1", []
        if scope:
            sql += " AND scope=?"
            args.append(scope)
        if query:
            for word in query.split():
                sql += " AND (text LIKE ? OR ref LIKE ?)"
                args += [f"%{word}%", f"%{word}%"]
        sql += " ORDER BY id DESC LIMIT ?"
        return [dict(r) for r in self._q(sql, tuple(args) + (limit,))]

    def delete_note(self, note_id: int) -> bool:
        cur = self.db.execute("DELETE FROM notes WHERE id=?", (note_id,))
        self.db.commit()
        return cur.rowcount > 0

    def start_session(self, profile: str) -> int:
        return self._x("INSERT INTO sessions (started_at, profile) VALUES (?,?)", (now_iso(), profile))

    def save_session_summary(self, session_id: int, summary: str, version: str | None = None) -> None:
        self._x("UPDATE sessions SET summary=?, ended_at=?, evidence_version=? WHERE id=?",
                (summary, now_iso(), version, session_id))

    def last_session_summary(self, before_id: int | None = None) -> dict | None:
        sql = "SELECT * FROM sessions WHERE summary IS NOT NULL AND summary != ''"
        args: tuple = ()
        if before_id:
            sql += " AND id < ?"
            args = (before_id,)
        rows = self._q(sql + " ORDER BY id DESC LIMIT 1", args)
        return dict(rows[0]) if rows else None

    def decisions(self, limit: int = 10) -> list[dict]:
        return [dict(r) for r in self._q("SELECT * FROM decisions ORDER BY id DESC LIMIT ?", (limit,))]

    # ---- approval gate ------------------------------------------------------------------

    def propose(self, tool: str, args: dict, preview: str, session_id: int | None = None) -> int:
        return self._x("INSERT INTO pending_actions (tool, args, preview, session_id, created_at) VALUES (?,?,?,?,?)",
                       (tool, json.dumps(args), preview, session_id, now_iso()))

    def pending(self, status: str = "pending") -> list[dict]:
        return [dict(r) for r in self._q("SELECT * FROM pending_actions WHERE status=? ORDER BY id", (status,))]

    def action(self, action_id: int) -> dict | None:
        rows = self._q("SELECT * FROM pending_actions WHERE id=?", (action_id,))
        return dict(rows[0]) if rows else None

    def decide_action(self, action_id: int, status: str, result: str = "", reason: str = "", by: str = "user") -> None:
        self._x("UPDATE pending_actions SET status=?, decided_at=?, result=? WHERE id=?",
                (status, now_iso(), result, action_id))
        self._x("INSERT INTO decisions (incident_id, action_id, decision, reason, by, at) VALUES (?,?,?,?,?,?)",
                (None, action_id, status, reason, by, now_iso()))

    # ---- usage ledger -------------------------------------------------------------------

    def record_usage(self, session_id: int | None, role: str, model: str, u: dict, provider: str = "openrouter",
                     question: str | None = None) -> None:
        self._x("INSERT INTO llm_usage (ts, session_id, role, model, prompt, completion, cached, cache_write, "
                "reasoning, cost, provider, estimated, question) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (now_iso(), session_id, role, model, u.get("prompt", 0), u.get("completion", 0), u.get("cached", 0),
                 u.get("cache_write", 0), u.get("reasoning", 0), u.get("cost", 0.0), provider,
                 1 if u.get("estimated") else 0, question))

    def usage_by_provider(self, session_id: int | None = None, since_iso: str | None = None,
                          by_model: bool = True) -> list[dict]:
        """Cost per provider (and model): calls, questions answered, tokens, cost, whether the cost is estimated."""
        group = "provider, model" if by_model else "provider"
        sql = (f"SELECT {group}, COUNT(*) AS calls, COUNT(DISTINCT question) AS questions, "
               "SUM(prompt) AS prompt, SUM(cached) AS cached, SUM(completion) AS completion, "
               "COALESCE(SUM(cost), 0) AS cost, MAX(estimated) AS estimated FROM llm_usage WHERE 1=1")
        args: list = []
        if session_id is not None:
            sql += " AND session_id=?"
            args.append(session_id)
        if since_iso:
            sql += " AND ts >= ?"
            args.append(since_iso)
        return [dict(r) for r in self._q(sql + f" GROUP BY {group} ORDER BY cost DESC, calls DESC", tuple(args))]

    def spent(self, session_id: int | None = None, since_iso: str | None = None) -> float:
        sql, args = "SELECT COALESCE(SUM(cost), 0) AS c FROM llm_usage WHERE 1=1", []
        if session_id is not None:
            sql += " AND session_id=?"
            args.append(session_id)
        if since_iso:
            sql += " AND ts >= ?"
            args.append(since_iso)
        return float(self._q(sql, tuple(args))[0]["c"])

    def usage_by_role(self, session_id: int | None = None) -> list[dict]:
        sql = ("SELECT role, model, COUNT(*) AS calls, SUM(prompt) AS prompt, SUM(cached) AS cached, "
               "SUM(completion) AS completion, SUM(cost) AS cost FROM llm_usage")
        args: tuple = ()
        if session_id is not None:
            sql += " WHERE session_id=?"
            args = (session_id,)
        return [dict(r) for r in self._q(sql + " GROUP BY role, model ORDER BY cost DESC", args)]

    # ---- http cache ---------------------------------------------------------------------

    def http_get(self, url: str) -> tuple[str | None, str | None, float | None]:
        rows = self._q("SELECT etag, body, fetched_at FROM http_cache WHERE url=?", (url,))
        return (rows[0]["etag"], rows[0]["body"], rows[0]["fetched_at"]) if rows else (None, None, None)

    def http_put(self, url: str, etag: str | None, body: str) -> None:
        self._x("INSERT OR REPLACE INTO http_cache VALUES (?,?,?,?)", (url, etag, body, time.time()))
