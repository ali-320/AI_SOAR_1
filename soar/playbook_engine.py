import contextlib
import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path

import yaml

from soar import config
from soar.audit import AuditLogger
from soar.connectors import ResponseConnectors

SEVERITY_RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}


class PlaybookEngine:
    """Declarative YAML playbook orchestrator with cooldown dedup and HITL approval queue."""

    def __init__(
        self,
        audit: AuditLogger,
        connectors: ResponseConnectors,
        playbooks_dir: Path | None = None,
        db_path: Path | str | None = None,
    ):
        self.audit = audit
        self.connectors = connectors
        self.playbooks_dir = Path(playbooks_dir or config.PLAYBOOKS_DIR)
        self.db_path = Path(db_path or config.DB_PATH)
        self._lock = threading.Lock()
        self.playbooks: list[dict] = []
        self._cooldowns: dict[tuple[str, str, str, str], float] = {}
        self._init_schema()
        self.load_playbooks()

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
                CREATE TABLE IF NOT EXISTS playbook_runs (
                    run_id TEXT PRIMARY KEY,
                    alert_id TEXT NOT NULL,
                    playbook_id TEXT NOT NULL,
                    playbook_name TEXT NOT NULL,
                    state TEXT NOT NULL,
                    steps_json TEXT NOT NULL,
                    started_at REAL NOT NULL,
                    finished_at REAL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS approvals (
                    approval_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    alert_id TEXT NOT NULL,
                    playbook_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    alert_snapshot_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    decided_by TEXT,
                    decision_note TEXT,
                    created_at REAL NOT NULL,
                    decided_at REAL
                )
                """
            )
            conn.commit()

    def load_playbooks(self) -> int:
        self.playbooks.clear()
        if not self.playbooks_dir.exists():
            return 0
        for path in sorted(self.playbooks_dir.glob("*.yml")):
            with open(path, "r", encoding="utf-8") as f:
                pb = yaml.safe_load(f)
            if pb and pb.get("enabled", True):
                self.playbooks.append(pb)
        return len(self.playbooks)

    def match_playbook(self, alert: dict) -> dict | None:
        sev = alert.get("severity", "LOW")
        rank = SEVERITY_RANK.get(sev, 0)
        techniques = {t.get("id") for t in alert.get("mitre_techniques", [])}
        if alert.get("primary_technique"):
            techniques.add(alert["primary_technique"])
        ioc_hit = bool(alert.get("ioc_hit"))

        for pb in self.playbooks:
            min_rank = SEVERITY_RANK.get(pb.get("min_severity", "HIGH"), 2)
            if rank < min_rank:
                continue
            if pb.get("ioc_hit_only") and not ioc_hit:
                continue
            pb_techs = set(pb.get("mitre_techniques", []))
            if ioc_hit and pb.get("id") == "PB-003":
                return pb
            if pb_techs and (pb_techs & techniques):
                return pb
        return None

    def run_for_alert(self, alert: dict) -> dict:
        t0 = time.perf_counter()
        pb = self.match_playbook(alert)
        if pb is None:
            return {"matched": False, "state": "NO_PLAYBOOK", "steps": [], "duration_ms": 0.0}

        dedup_key = (
            pb["id"],
            str(alert.get("host", "")),
            str(alert.get("source_ip", "")),
            str(alert.get("primary_technique", "")),
        )
        now = time.time()
        cooldown = int(pb.get("cooldown_seconds", config.DEFAULT_COOLDOWN_SEC))

        with self._lock:
            last_run = self._cooldowns.get(dedup_key)
            if last_run is not None and (now - last_run) < cooldown:
                self.audit.log(
                    "playbook_engine",
                    "PLAYBOOK_SUPPRESSED",
                    alert["alert_id"],
                    {"playbook_id": pb["id"], "dedup_key": list(dedup_key), "cooldown_sec": cooldown},
                )
                return {
                    "matched": True,
                    "playbook_id": pb["id"],
                    "playbook_name": pb["name"],
                    "state": "SUPPRESSED",
                    "steps": [],
                    "duration_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                }
            self._cooldowns[dedup_key] = now

        run_id = f"RUN-{uuid.uuid4().hex[:10].upper()}"
        step_results = []
        state = "RESOLVED"
        pending_approval_ids = []

        for step in pb.get("steps", []):
            action = step["action"]
            params = {k: v for k, v in step.items() if k not in {"action", "require_approval"}}
            if step.get("require_approval", False):
                approval_id = f"APR-{uuid.uuid4().hex[:8].upper()}"
                with self._connect() as conn:
                    conn.execute(
                        """
                        INSERT INTO approvals
                        (approval_id, run_id, alert_id, playbook_id, action, params_json, alert_snapshot_json, status, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, 'PENDING', ?)
                        """,
                        (
                            approval_id,
                            run_id,
                            alert["alert_id"],
                            pb["id"],
                            action,
                            json.dumps(params),
                            json.dumps(alert, default=str),
                            time.time(),
                        ),
                    )
                    conn.commit()
                pending_approval_ids.append(approval_id)
                state = "AWAITING_APPROVAL"
                res = {
                    "status": "awaiting_approval",
                    "action": action,
                    "approval_id": approval_id,
                    "message": f"Queued '{action}' for human approval ({approval_id}).",
                }
            else:
                res = self.connectors.execute(action, alert, params)
                if res.get("status") == "failed":
                    state = "FAILED"

            step_results.append(res)
            self.audit.log(
                "playbook_engine",
                f"STEP_{res['status'].upper()}",
                run_id,
                {"alert_id": alert["alert_id"], "playbook_id": pb["id"], "step": res},
            )

        finished_at = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO playbook_runs
                (run_id, alert_id, playbook_id, playbook_name, state, steps_json, started_at, finished_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (run_id, alert["alert_id"], pb["id"], pb["name"], state, json.dumps(step_results), now, finished_at),
            )
            conn.commit()

        return {
            "matched": True,
            "run_id": run_id,
            "playbook_id": pb["id"],
            "playbook_name": pb["name"],
            "state": state,
            "steps": step_results,
            "pending_approvals": pending_approval_ids,
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def list_approvals(self, status: str | None = None) -> list[dict]:
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM approvals WHERE status = ? ORDER BY created_at DESC", (status,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM approvals ORDER BY created_at DESC LIMIT 100").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["params"] = json.loads(d.pop("params_json"))
            d["alert"] = json.loads(d.pop("alert_snapshot_json"))
            out.append(d)
        return out

    def decide_approval(self, approval_id: str, approve: bool, actor: str = "soc-analyst", note: str = "") -> dict:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM approvals WHERE approval_id = ?", (approval_id,)).fetchone()
            if row is None:
                return {"ok": False, "error": f"Approval {approval_id} not found."}
            if row["status"] != "PENDING":
                return {"ok": False, "error": f"Approval {approval_id} already decided ({row['status']})."}

            alert = json.loads(row["alert_snapshot_json"])
            params = json.loads(row["params_json"])
            new_status = "APPROVED" if approve else "REJECTED"
            conn.execute(
                "UPDATE approvals SET status = ?, decided_by = ?, decision_note = ?, decided_at = ? WHERE approval_id = ?",
                (new_status, actor, note, time.time(), approval_id),
            )
            conn.commit()

        action_result = None
        if approve:
            action_result = self.connectors.execute(row["action"], alert, params)
            run_state = "RESOLVED" if action_result.get("status") != "failed" else "FAILED"
        else:
            run_state = "REJECTED"

        with self._connect() as conn:
            conn.execute("UPDATE playbook_runs SET state = ?, finished_at = ? WHERE run_id = ?", (run_state, time.time(), row["run_id"]))
            conn.commit()

        self.audit.log(
            actor,
            f"APPROVAL_{new_status}",
            approval_id,
            {"run_id": row["run_id"], "action": row["action"], "note": note, "result": action_result},
        )
        return {"ok": True, "approval_id": approval_id, "status": new_status, "action_result": action_result}
