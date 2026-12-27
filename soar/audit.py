import contextlib
import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path

from soar import config

GENESIS_HASH = "0" * 64


class AuditLogger:
    """Append-only, SHA-256 hash-chained audit ledger for tamper-evident SOAR actions."""

    def __init__(self, db_path: Path | str | None = None):
        self.db_path = Path(db_path or config.DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return contextlib.closing(conn)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    actor TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    entity_id TEXT,
                    payload_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    record_hash TEXT NOT NULL
                )
                """
            )
            conn.commit()

    @staticmethod
    def _compute_hash(ts: float, actor: str, event_type: str, entity_id: str, payload_json: str, prev_hash: str) -> str:
        raw = f"{ts:.6f}|{actor}|{event_type}|{entity_id}|{payload_json}|{prev_hash}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def log(self, actor: str, event_type: str, entity_id: str, payload: dict) -> dict:
        ts = round(time.time(), 6)
        payload_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT record_hash FROM audit_log ORDER BY id DESC LIMIT 1").fetchone()
            prev_hash = row["record_hash"] if row else GENESIS_HASH
            rec_hash = self._compute_hash(ts, actor, event_type, entity_id or "", payload_json, prev_hash)
            cur = conn.execute(
                """
                INSERT INTO audit_log (ts, actor, event_type, entity_id, payload_json, prev_hash, record_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (ts, actor, event_type, entity_id or "", payload_json, prev_hash, rec_hash),
            )
            conn.commit()
            return {
                "id": cur.lastrowid,
                "ts": ts,
                "actor": actor,
                "event_type": event_type,
                "entity_id": entity_id,
                "payload": payload,
                "prev_hash": prev_hash,
                "record_hash": rec_hash,
            }

    def list_recent(self, limit: int = 100) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, ts, actor, event_type, entity_id, payload_json, prev_hash, record_hash "
                "FROM audit_log ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "ts": r["ts"],
                "actor": r["actor"],
                "event_type": r["event_type"],
                "entity_id": r["entity_id"],
                "payload": json.loads(r["payload_json"]),
                "prev_hash": r["prev_hash"],
                "record_hash": r["record_hash"],
            }
            for r in rows
        ]

    def verify_integrity(self) -> dict:
        """Walk the entire hash chain from genesis and detect any modification or deletion."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, ts, actor, event_type, entity_id, payload_json, prev_hash, record_hash "
                "FROM audit_log ORDER BY id ASC"
            ).fetchall()

        expected_prev = GENESIS_HASH
        for r in rows:
            if r["prev_hash"] != expected_prev:
                return {
                    "valid": False,
                    "checked_records": r["id"],
                    "total_records": len(rows),
                    "broken_at_id": r["id"],
                    "reason": "prev_hash chain break",
                }
            recomputed = self._compute_hash(
                r["ts"], r["actor"], r["event_type"], r["entity_id"], r["payload_json"], r["prev_hash"]
            )
            if r["record_hash"] != recomputed:
                return {
                    "valid": False,
                    "checked_records": r["id"],
                    "total_records": len(rows),
                    "broken_at_id": r["id"],
                    "reason": "record_hash mismatch (tampered payload)",
                }
            expected_prev = r["record_hash"]

        return {
            "valid": True,
            "checked_records": len(rows),
            "total_records": len(rows),
            "head_hash": expected_prev,
        }
