"""Durable redacted agent state with atomic idempotency, CAS and execution leases."""

from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from app.agent.schemas import AgentRequest, AgentRunResponse, AgentTrace, LearningPreferences

TERMINAL = {"completed", "blocked", "failed", "cancelled"}


class TraceConflict(ValueError):
    pass


class IdempotencyConflict(TraceConflict):
    pass


class TraceBusy(TraceConflict):
    pass


@dataclass
class StoredRun:
    trace: AgentTrace
    request: AgentRequest | None
    response: AgentRunResponse | None
    fingerprint: str
    lease_owner: str | None
    lease_until: float | None
    confirmation: dict | None
    action_state: str | None
    action_result: dict | None


def request_fingerprint(request: AgentRequest, url: str | None = None) -> str:
    payload = request.model_dump(exclude={"idempotency_key"})
    return hashlib.sha256(
        json.dumps({"request": payload, "url": url}, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


class AgentSessionStore:
    def __init__(self, path: Path, retention_seconds: int = 86400, clock=None):
        if retention_seconds <= 0:
            raise ValueError("retention_seconds must be positive")
        self.path = Path(path)
        self.retention_seconds = retention_seconds
        self.clock = clock or time.time
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db(write=True) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS agent_runs (
                trace_id TEXT PRIMARY KEY, session_id TEXT, version INTEGER NOT NULL,
                status TEXT NOT NULL, payload_json TEXT NOT NULL, request_json TEXT,
                response_json TEXT, idempotency_key TEXT UNIQUE, request_hash TEXT NOT NULL,
                created_at REAL NOT NULL, updated_at REAL NOT NULL, expires_at REAL NOT NULL,
                lease_owner TEXT, lease_until REAL, confirmation_json TEXT, action_state TEXT,
                action_result_json TEXT)""")
            db.execute("CREATE INDEX IF NOT EXISTS agent_runs_expiry ON agent_runs(expires_at)")
            db.execute("""CREATE TABLE IF NOT EXISTS agent_preferences (
                session_id TEXT PRIMARY KEY, preferences_json TEXT NOT NULL, expires_at REAL NOT NULL)""")
            db.execute("CREATE TABLE IF NOT EXISTS agent_secrets (name TEXT PRIMARY KEY, value TEXT NOT NULL)")
            # Preserve pre-checkpoint prototype traces without claiming they are resumable.
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='agent_traces'").fetchone():
                for row in db.execute("SELECT * FROM agent_traces").fetchall():
                    try:
                        trace = AgentTrace.model_validate_json(row["payload_json"])
                    except ValueError:
                        continue
                    trace.version = row["version"]
                    trace.created_at, trace.updated_at = row["created_at"], row["updated_at"]
                    trace.expires_at = row["updated_at"] + self.retention_seconds
                    db.execute(
                        """INSERT OR IGNORE INTO agent_runs
                        (trace_id,session_id,version,status,payload_json,idempotency_key,request_hash,created_at,updated_at,expires_at)
                        VALUES (?,?,?,?,?,?,?,?,?,?)""",
                        (
                            trace.trace_id,
                            trace.session_id,
                            trace.version,
                            trace.status,
                            trace.model_dump_json(),
                            row["idempotency_key"],
                            "",
                            trace.created_at,
                            trace.updated_at,
                            trace.expires_at,
                        ),
                    )
                # Old table would otherwise retain sensitive/expired duplicate payloads.
                db.execute("DROP TABLE agent_traces")
        self.delete_expired()

    @contextmanager
    def _db(self, *, write=False):
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA secure_delete=ON")
        try:
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
            if write:
                db.commit()
        except BaseException:
            if write:
                db.rollback()
            raise
        finally:
            db.close()

    def _row(self, row) -> StoredRun | None:
        if row is None:
            return None
        trace = AgentTrace.model_validate_json(row["payload_json"])
        trace.version, trace.status = row["version"], row["status"]
        trace.created_at, trace.updated_at, trace.expires_at = row["created_at"], row["updated_at"], row["expires_at"]
        return StoredRun(
            trace,
            AgentRequest.model_validate_json(row["request_json"]) if row["request_json"] else None,
            AgentRunResponse.model_validate_json(row["response_json"]) if row["response_json"] else None,
            row["request_hash"],
            row["lease_owner"],
            row["lease_until"],
            json.loads(row["confirmation_json"]) if row["confirmation_json"] else None,
            row["action_state"],
            json.loads(row["action_result_json"]) if row["action_result_json"] else None,
        )

    def get_record(self, trace_id: str) -> StoredRun | None:
        with self._db() as db:
            return self._row(
                db.execute(
                    "SELECT * FROM agent_runs WHERE trace_id=? AND expires_at>?", (trace_id, self.clock())
                ).fetchone()
            )

    def get(self, trace_id: str) -> AgentTrace | None:
        record = self.get_record(trace_id)
        return record.trace if record else None

    def get_by_idempotency(self, key: str) -> AgentTrace | None:
        with self._db() as db:
            record = self._row(
                db.execute(
                    "SELECT * FROM agent_runs WHERE idempotency_key=? AND expires_at>?", (key, self.clock())
                ).fetchone()
            )
            return record.trace if record else None

    def create_run(
        self, trace: AgentTrace, request: AgentRequest, fingerprint: str, *, confirmation=None
    ) -> tuple[StoredRun, bool]:
        now = self.clock()
        with self._db(write=True) as db:
            db.execute("DELETE FROM agent_runs WHERE expires_at<=?", (now,))
            if request.idempotency_key:
                row = db.execute(
                    "SELECT * FROM agent_runs WHERE idempotency_key=?", (request.idempotency_key,)
                ).fetchone()
                if row:
                    if row["request_hash"] != fingerprint:
                        raise IdempotencyConflict("idempotency_key_conflict")
                    return self._row(row), False
            trace.version = 1
            trace.created_at = trace.updated_at = now
            trace.expires_at = now + self.retention_seconds
            db.execute(
                """INSERT INTO agent_runs
                (trace_id,session_id,version,status,payload_json,request_json,idempotency_key,request_hash,
                 created_at,updated_at,expires_at,confirmation_json,action_state)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    trace.trace_id,
                    trace.session_id,
                    trace.version,
                    trace.status,
                    trace.model_dump_json(),
                    request.model_dump_json(),
                    request.idempotency_key,
                    fingerprint,
                    now,
                    now,
                    trace.expires_at,
                    json.dumps(confirmation) if confirmation else None,
                    "pending" if confirmation else None,
                ),
            )
            return (
                self._row(db.execute("SELECT * FROM agent_runs WHERE trace_id=?", (trace.trace_id,)).fetchone()),
                True,
            )

    def save(
        self, trace: AgentTrace, *, idempotency_key=None, expected_version=None, request=None, response=None, owner=None
    ) -> AgentTrace:
        now = self.clock()
        with self._db(write=True) as db:
            row = db.execute("SELECT * FROM agent_runs WHERE trace_id=?", (trace.trace_id,)).fetchone()
            if row is None:
                if owner:
                    raise TraceConflict("trace_not_found")
                trace.version = 1
                trace.created_at = trace.updated_at = now
                trace.expires_at = now + self.retention_seconds
                db.execute(
                    """INSERT INTO agent_runs
                    (trace_id,session_id,version,status,payload_json,request_json,response_json,idempotency_key,
                     request_hash,created_at,updated_at,expires_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        trace.trace_id,
                        trace.session_id,
                        trace.version,
                        trace.status,
                        trace.model_dump_json(),
                        request.model_dump_json() if request else None,
                        response.model_dump_json() if response else None,
                        idempotency_key,
                        request_fingerprint(request) if request else "",
                        now,
                        now,
                        trace.expires_at,
                    ),
                )
                return trace
            expected = trace.version if expected_version is None else expected_version
            if expected != row["version"]:
                raise TraceConflict("trace_version_conflict")
            if row["status"] == "cancelled" and trace.status != "cancelled":
                raise TraceConflict("trace_cancelled")
            if owner and (row["lease_owner"] != owner or (row["lease_until"] or 0) <= now):
                raise TraceBusy("execution_lease_lost")
            trace.version = row["version"] + 1
            trace.created_at, trace.updated_at, trace.expires_at = row["created_at"], now, row["expires_at"]
            if response is not None:
                response.trace.version = trace.version
                response.trace.created_at, response.trace.updated_at, response.trace.expires_at = (
                    trace.created_at,
                    now,
                    trace.expires_at,
                )
            db.execute(
                """UPDATE agent_runs SET version=?,status=?,payload_json=?,updated_at=?,
                request_json=COALESCE(?,request_json),response_json=COALESCE(?,response_json) WHERE trace_id=?""",
                (
                    trace.version,
                    trace.status,
                    trace.model_dump_json(),
                    now,
                    request.model_dump_json() if request else None,
                    response.model_dump_json() if response else None,
                    trace.trace_id,
                ),
            )
        return trace

    def claim(self, trace_id: str, owner: str, lease_seconds: float) -> StoredRun:
        now = self.clock()
        with self._db(write=True) as db:
            row = db.execute("SELECT * FROM agent_runs WHERE trace_id=? AND expires_at>?", (trace_id, now)).fetchone()
            if not row:
                raise TraceConflict("trace_not_found")
            if row["lease_owner"] and (row["lease_until"] or 0) > now:
                raise TraceBusy("trace_already_running")
            if row["status"] in TERMINAL or row["status"] == "awaiting_confirmation":
                raise TraceConflict("trace_not_resumable")
            record = self._row(row)
            trace = record.trace
            trace.status = "running"
            trace.version += 1
            trace.updated_at = now
            db.execute(
                "UPDATE agent_runs SET version=?,status=?,payload_json=?,updated_at=?,lease_owner=?,lease_until=? WHERE trace_id=?",
                (trace.version, trace.status, trace.model_dump_json(), now, owner, now + lease_seconds, trace_id),
            )
            return self._row(db.execute("SELECT * FROM agent_runs WHERE trace_id=?", (trace_id,)).fetchone())

    def release(self, trace_id: str, owner: str):
        with self._db(write=True) as db:
            db.execute(
                "UPDATE agent_runs SET lease_owner=NULL,lease_until=NULL WHERE trace_id=? AND lease_owner=?",
                (trace_id, owner),
            )

    def is_cancelled(self, trace_id: str) -> bool:
        record = self.get_record(trace_id)
        return record is None or record.trace.status == "cancelled"

    def cancel(self, trace_id: str) -> StoredRun | None:
        with self._db(write=True) as db:
            row = db.execute(
                "SELECT * FROM agent_runs WHERE trace_id=? AND expires_at>?", (trace_id, self.clock())
            ).fetchone()
            if row is None:
                return None
            if row["status"] in TERMINAL:
                return self._row(row)
            trace = self._row(row).trace
            trace.status, trace.version, trace.updated_at = "cancelled", trace.version + 1, self.clock()
            trace.errors.append("cancelled")
            if row["action_state"] == "executing":
                trace.errors.append("cancelled_action_may_complete")
            db.execute(
                """UPDATE agent_runs SET version=?,status=?,payload_json=?,response_json=NULL,
                       updated_at=?,lease_owner=NULL,lease_until=NULL WHERE trace_id=?""",
                (trace.version, trace.status, trace.model_dump_json(), trace.updated_at, trace_id),
            )
            return self._row(db.execute("SELECT * FROM agent_runs WHERE trace_id=?", (trace_id,)).fetchone())

    def get_secret(self, name="confirmation-signing-key") -> str:
        with self._db(write=True) as db:
            row = db.execute("SELECT value FROM agent_secrets WHERE name=?", (name,)).fetchone()
            if row:
                return row["value"]
            value = secrets.token_hex(32)
            db.execute("INSERT INTO agent_secrets VALUES (?,?)", (name, value))
            return value

    def remember_preferences(self, session_id, preferences):
        values = LearningPreferences.model_validate(preferences).model_dump()
        with self._db(write=True) as db:
            db.execute(
                "INSERT OR REPLACE INTO agent_preferences VALUES (?,?,?)",
                (session_id, json.dumps(values), self.clock() + self.retention_seconds),
            )

    def get_preferences(self, session_id) -> dict:
        with self._db() as db:
            row = db.execute(
                "SELECT preferences_json FROM agent_preferences WHERE session_id=? AND expires_at>?",
                (session_id, self.clock()),
            ).fetchone()
            return json.loads(row[0]) if row else {}

    def delete_expired(self, now=None) -> int:
        now = self.clock() if now is None else now
        with self._db(write=True) as db:
            count = db.execute("DELETE FROM agent_runs WHERE expires_at<=?", (now,)).rowcount
            db.execute("DELETE FROM agent_preferences WHERE expires_at<=?", (now,))
            return count

    def close(self):
        # Connections are scoped to each operation; no long-lived handle remains.
        return None

    def authorize_action(self, trace_id, expected_version, owner, lease_seconds):
        now = self.clock()
        with self._db(write=True) as db:
            row = db.execute("SELECT * FROM agent_runs WHERE trace_id=? AND expires_at>?", (trace_id, now)).fetchone()
            if (
                not row
                or row["version"] != expected_version
                or row["status"] != "awaiting_confirmation"
                or row["action_state"] != "pending"
            ):
                raise TraceConflict("confirmation_already_used_or_trace_changed")
            record = self._row(row)
            confirmation = record.confirmation
            if confirmation["expires_at"] <= now:
                raise TraceConflict("confirmation_expired")
            confirmation["execution_owner"] = owner
            trace = record.trace
            trace.status, trace.version, trace.updated_at = "running", trace.version + 1, now
            trace.current_step_id = "external_ingest"
            db.execute(
                """UPDATE agent_runs SET version=?,status=?,payload_json=?,updated_at=?,
                lease_owner=?,lease_until=?,confirmation_json=?,action_state='executing' WHERE trace_id=?""",
                (
                    trace.version,
                    trace.status,
                    trace.model_dump_json(),
                    now,
                    owner,
                    now + lease_seconds,
                    json.dumps(confirmation),
                    trace_id,
                ),
            )
            return self._row(db.execute("SELECT * FROM agent_runs WHERE trace_id=?", (trace_id,)).fetchone())

    def finish_action(self, trace_id, owner, *, success, result):
        with self._db(write=True) as db:
            row = db.execute("SELECT * FROM agent_runs WHERE trace_id=?", (trace_id,)).fetchone()
            if not row:
                raise TraceConflict("trace_not_found")
            record = self._row(row)
            if record.action_state != "executing" or record.confirmation.get("execution_owner") != owner:
                raise TraceConflict("action_owner_conflict")
            trace = record.trace
            if trace.status != "cancelled":
                trace.status = "planned" if success else "failed"
            if not success:
                trace.errors.append("external_action_outcome_uncertain")
            trace.current_step_id = None
            trace.version += 1
            trace.updated_at = self.clock()
            db.execute(
                """UPDATE agent_runs SET version=?,status=?,payload_json=?,updated_at=?,
                lease_owner=NULL,lease_until=NULL,action_state=?,action_result_json=? WHERE trace_id=?""",
                (
                    trace.version,
                    trace.status,
                    trace.model_dump_json(),
                    trace.updated_at,
                    "completed" if success else "uncertain",
                    json.dumps(result),
                    trace_id,
                ),
            )
            return self._row(db.execute("SELECT * FROM agent_runs WHERE trace_id=?", (trace_id,)).fetchone())
