import contextlib
import sqlite3
import threading
import time
from pathlib import Path

from soar import config
from soar.audit import AuditLogger


class ResponseConnectors:
    """Safe, idempotent, allowlist-protected response action connectors.

    Defaults to DRY_RUN=True so demos record the exact firewall/EDR command that WOULD
    execute without risking host lockout or accidental process termination.
    """

    def __init__(self, audit: AuditLogger, db_path: Path | str | None = None, dry_run: bool | None = None):
        self.audit = audit
        self.db_path = Path(db_path or config.DB_PATH)
        self.dry_run = config.DRY_RUN if dry_run is None else dry_run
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
                CREATE TABLE IF NOT EXISTS blocked_ips (
                    ip TEXT PRIMARY KEY,
                    reason TEXT,
                    alert_id TEXT,
                    blocked_at REAL,
                    expires_at REAL,
                    mode TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS isolated_hosts (
                    host TEXT PRIMARY KEY,
                    reason TEXT,
                    alert_id TEXT,
                    isolated_at REAL,
                    mode TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tickets (
                    ticket_id TEXT PRIMARY KEY,
                    alert_id TEXT,
                    severity TEXT,
                    summary TEXT,
                    status TEXT,
                    created_at REAL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS terminated_pids (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    host TEXT,
                    pid INTEGER,
                    process_name TEXT,
                    alert_id TEXT,
                    terminated_at REAL,
                    mode TEXT
                )
                """
            )
            conn.commit()

    def _mode_str(self) -> str:
        return "dry_run" if self.dry_run else "enforce"

    def execute(self, action: str, alert: dict, params: dict) -> dict:
        handler = getattr(self, f"_act_{action}", None)
        if handler is None:
            return {"status": "failed", "action": action, "message": f"Unknown connector action: {action}"}
        return handler(alert, params)

    def _act_enrich_host_context(self, alert: dict, params: dict) -> dict:
        return {
            "status": "succeeded",
            "action": "enrich_host_context",
            "mode": self._mode_str(),
            "message": f"Collected host context for {alert.get('host')} (uid={alert.get('user_id')}, pid={alert.get('pid')}).",
        }

    def _act_create_incident_ticket(self, alert: dict, params: dict) -> dict:
        ticket_id = f"INC-{alert['alert_id'][-6:].upper()}"
        summary = params.get("summary") or f"{alert.get('primary_technique')} on {alert.get('host')}"
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO tickets (ticket_id, alert_id, severity, summary, status, created_at) "
                "VALUES (?, ?, ?, ?, 'OPEN', ?)",
                (ticket_id, alert["alert_id"], alert["severity"], summary, time.time()),
            )
            conn.commit()
        return {
            "status": "succeeded",
            "action": "create_incident_ticket",
            "mode": self._mode_str(),
            "ticket_id": ticket_id,
            "message": f"Created ticket {ticket_id}: {summary}",
        }

    def _act_block_source_ip(self, alert: dict, params: dict) -> dict:
        ip = str(params.get("target") or alert.get("source_ip") or "").strip()
        if not ip or ip in config.PROTECTED_IPS:
            return {
                "status": "skipped_protected",
                "action": "block_source_ip",
                "mode": self._mode_str(),
                "target": ip,
                "message": f"Safeguard prevented blocking protected/unknown IP '{ip}'.",
            }
        ttl_min = int(params.get("ttl_minutes", 60))
        now = time.time()
        with self._lock, self._connect() as conn:
            existing = conn.execute("SELECT ip FROM blocked_ips WHERE ip = ?", (ip,)).fetchone()
            if existing:
                return {
                    "status": "already_applied",
                    "action": "block_source_ip",
                    "mode": self._mode_str(),
                    "target": ip,
                    "message": f"IP {ip} already blocked (idempotent skip).",
                }
            conn.execute(
                "INSERT INTO blocked_ips (ip, reason, alert_id, blocked_at, expires_at, mode) VALUES (?, ?, ?, ?, ?, ?)",
                (ip, alert.get("primary_technique_name", "malicious"), alert["alert_id"], now, now + ttl_min * 60, self._mode_str()),
            )
            conn.commit()
        cmd = f"iptables -A INPUT -s {ip} -j DROP"
        return {
            "status": "succeeded",
            "action": "block_source_ip",
            "mode": self._mode_str(),
            "target": ip,
            "simulated_command": cmd,
            "message": f"[{self._mode_str()}] Blocked IP {ip} for {ttl_min}m ({cmd}).",
        }

    def _act_terminate_process(self, alert: dict, params: dict) -> dict:
        host = str(alert.get("host", "unknown"))
        pid = int(params.get("pid", alert.get("pid", 0)) or 0)
        proc_name = str(alert.get("process_name", "")).lower()
        if pid in config.PROTECTED_PIDS or proc_name in config.PROTECTED_PROCESSES:
            return {
                "status": "skipped_protected",
                "action": "terminate_process",
                "mode": self._mode_str(),
                "message": f"Safeguard prevented terminating critical process '{proc_name}' (PID {pid}).",
            }
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO terminated_pids (host, pid, process_name, alert_id, terminated_at, mode) VALUES (?, ?, ?, ?, ?, ?)",
                (host, pid, proc_name, alert["alert_id"], time.time(), self._mode_str()),
            )
            conn.commit()
        cmd = f"ssh {host} 'kill -9 {pid}'"
        return {
            "status": "succeeded",
            "action": "terminate_process",
            "mode": self._mode_str(),
            "target": f"{host}:{pid}",
            "simulated_command": cmd,
            "message": f"[{self._mode_str()}] Terminated '{proc_name}' (PID {pid}) on {host}.",
        }

    def _act_isolate_host(self, alert: dict, params: dict) -> dict:
        host = str(alert.get("host", "unknown"))
        with self._lock, self._connect() as conn:
            existing = conn.execute("SELECT host FROM isolated_hosts WHERE host = ?", (host,)).fetchone()
            if existing:
                return {
                    "status": "already_applied",
                    "action": "isolate_host",
                    "mode": self._mode_str(),
                    "target": host,
                    "message": f"Host {host} already isolated (idempotent skip).",
                }
            conn.execute(
                "INSERT INTO isolated_hosts (host, reason, alert_id, isolated_at, mode) VALUES (?, ?, ?, ?, ?)",
                (host, alert.get("primary_technique_name", "critical"), alert["alert_id"], time.time(), self._mode_str()),
            )
            conn.commit()
        cmd = f"iptables -P INPUT DROP && iptables -P OUTPUT DROP  # host={host}"
        return {
            "status": "succeeded",
            "action": "isolate_host",
            "mode": self._mode_str(),
            "target": host,
            "simulated_command": cmd,
            "message": f"[{self._mode_str()}] Isolated host {host} from network.",
        }

    def _act_notify_webhook(self, alert: dict, params: dict) -> dict:
        channel = params.get("channel", "soc-alerts")
        msg = params.get("message") or f"[{alert['severity']}] {alert['alert_id']} on {alert['host']}"
        return {
            "status": "succeeded",
            "action": "notify_webhook",
            "mode": self._mode_str(),
            "channel": channel,
            "message": f"Notification dispatched to #{channel}: {msg}",
        }

    def get_state_summary(self) -> dict:
        with self._connect() as conn:
            blocked = conn.execute("SELECT * FROM blocked_ips ORDER BY blocked_at DESC").fetchall()
            isolated = conn.execute("SELECT * FROM isolated_hosts ORDER BY isolated_at DESC").fetchall()
            tickets = conn.execute("SELECT * FROM tickets ORDER BY created_at DESC").fetchall()
            term = conn.execute("SELECT * FROM terminated_pids ORDER BY terminated_at DESC").fetchall()
        return {
            "blocked_ips": [dict(r) for r in blocked],
            "isolated_hosts": [dict(r) for r in isolated],
            "tickets": [dict(r) for r in tickets],
            "terminated_pids": [dict(r) for r in term],
        }
