"""Unified local AI-SOAR orchestration pipeline connecting all stages end-to-end."""

from __future__ import annotations

import contextlib
import json
import sqlite3
import time
import uuid
from collections import defaultdict
from pathlib import Path

from soar import config
from soar.audit import AuditLogger
from soar.connectors import ResponseConnectors
from soar.detector import LocalHybridDetector
from soar.enricher import ThreatIntelEnricher
from soar.llm_triage import LocalLLMTriage
from soar.mitre_catalog import MITRE_CATALOG, technique_details
from soar.playbook_engine import PlaybookEngine
from soar.risk import compute_risk_score
from soar.system_view import summarize_args


class AISOARPipeline:
    def __init__(
        self,
        db_path: Path | str | None = None,
        dry_run: bool | None = None,
        model_path: Path | str | None = None,
        allow_llm_network: bool = True,
    ):
        self.db_path = Path(db_path or config.DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.allow_llm_network = allow_llm_network

        self.audit = AuditLogger(db_path=self.db_path)
        self.enricher = ThreatIntelEnricher()
        self.detector = LocalHybridDetector.load(path=model_path or config.LOCAL_MODEL_PATH)
        self.llm_triage = LocalLLMTriage()
        self.connectors = ResponseConnectors(audit=self.audit, db_path=self.db_path, dry_run=dry_run)
        self.playbook_engine = PlaybookEngine(audit=self.audit, connectors=self.connectors, db_path=self.db_path)
        self._burst_counts: dict[tuple[str, str], int] = defaultdict(int)
        self._event_log: list[dict] = []
        self._event_log_max = 500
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
                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id TEXT PRIMARY KEY,
                    ts REAL NOT NULL,
                    host TEXT,
                    source_ip TEXT,
                    event_name TEXT,
                    process_name TEXT,
                    pid INTEGER,
                    user_id INTEGER,
                    return_value INTEGER,
                    ensemble_score REAL,
                    severity TEXT,
                    risk_score REAL,
                    primary_technique TEXT,
                    primary_technique_name TEXT,
                    primary_tactic TEXT,
                    ioc_hit INTEGER,
                    playbook_id TEXT,
                    playbook_state TEXT,
                    triage_engine TEXT,
                    triage_summary TEXT,
                    triage_verdict TEXT,
                    triage_next_steps TEXT,
                    triage_json TEXT,
                    detect_ms REAL,
                    respond_ms REAL,
                    raw_json TEXT
                )
                """
            )
            existing_cols = {r[1] for r in conn.execute("PRAGMA table_info(alerts)").fetchall()}
            for col, ddl in (
                ("triage_verdict", "TEXT"),
                ("triage_next_steps", "TEXT"),
                ("triage_json", "TEXT"),
            ):
                if col not in existing_cols:
                    conn.execute(f"ALTER TABLE alerts ADD COLUMN {col} {ddl}")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS metrics_counters (
                    key TEXT PRIMARY KEY,
                    val REAL NOT NULL
                )
                """
            )
            conn.commit()

    def _inc_counter(self, key: str, delta: float = 1.0) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO metrics_counters (key, val) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET val = val + excluded.val",
                (key, delta),
            )
            conn.commit()

    def process_event(self, event: dict, use_llm: bool | None = None) -> dict:
        """Process one standardized BETH event: Detect -> Enrich -> Score -> Triage -> Respond."""
        t_start = time.perf_counter()
        self._inc_counter("events_processed", 1.0)

        details = event.get("details", {})
        host = str(details.get("hostName", event.get("source_ip", "unknown")))
        source_ip = str(event.get("source_ip", "unknown"))
        event_name = str(details.get("eventName", "unknown"))

        # 1) AI/ML Detection
        det_res = self.detector.score_event_live(event)
        detect_ms = round((time.perf_counter() - t_start) * 1000.0, 3)

        # 2) Threat Intel & MITRE Enrichment
        enrichment = self.enricher.enrich(event)

        # Track burst count per (host, event_name)
        burst_key = (host, event_name)
        if det_res["is_malicious"] or enrichment["ioc_hit"]:
            self._burst_counts[burst_key] += 1
        repeat_count = self._burst_counts.get(burst_key, 1)

        # 3) Risk Scoring (0-100)
        risk_res = compute_risk_score(
            event=event,
            ml_probability=det_res["ensemble"],
            enrichment=enrichment,
            repeat_count=repeat_count,
        )

        # Only promote to alert if malicious by ML, IOC hit, or MEDIUM+ risk
        should_alert = det_res["is_malicious"] or enrichment["ioc_hit"] or risk_res["risk_score"] >= config.SEVERITY_THRESHOLDS["MEDIUM"]
        if not should_alert:
            self._record_event(event, det_res, enrichment, risk_res, alerted=False)
            return {
                "alerted": False,
                "detection": det_res,
                "risk": risk_res,
                "enrichment": enrichment,
                "detect_ms": detect_ms,
            }

        alert_id = f"ALT-{uuid.uuid4().hex[:10].upper()}"
        alert = {
            "alert_id": alert_id,
            "timestamp": float(event.get("timestamp", time.time())),
            "host": host,
            "source_ip": source_ip,
            "event_name": event_name,
            "process_name": str(details.get("processName", "")),
            "pid": int(details.get("processId", 0) or 0),
            "user_id": int(details.get("userId", -1) if details.get("userId") is not None else -1),
            "return_value": int(details.get("returnValue", 0) or 0),
            "ensemble_score": det_res["ensemble"],
            "model_scores": det_res,
            "risk_score": risk_res["risk_score"],
            "severity": risk_res["severity"],
            "risk_factors": risk_res["factors"],
            "mitre_techniques": enrichment["mitre_techniques"],
            "primary_technique": enrichment["primary_technique"],
            "primary_technique_name": enrichment["primary_technique_name"],
            "primary_tactic": enrichment["primary_tactic"],
            "ioc_matches": enrichment["ioc_matches"],
            "ioc_hit": enrichment["ioc_hit"],
            "args": details.get("args", []) if isinstance(details.get("args", []), list) else [],
        }

        # 4) Optional local LLM triage (Ollama) with offline deterministic fallback
        allow_net = self.allow_llm_network if use_llm is None else use_llm
        triage = self.llm_triage.triage(alert, allow_network=allow_net)
        alert["triage"] = triage

        # 5) Automated Playbook Orchestration & Safe Response
        t_resp = time.perf_counter()
        pb_res = self.playbook_engine.run_for_alert(alert)
        respond_ms = round((time.perf_counter() - t_resp) * 1000.0, 3)
        alert["playbook"] = pb_res
        alert["detect_ms"] = detect_ms
        alert["respond_ms"] = respond_ms

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO alerts (
                    alert_id, ts, host, source_ip, event_name, process_name, pid, user_id, return_value,
                    ensemble_score, severity, risk_score, primary_technique, primary_technique_name,
                    primary_tactic, ioc_hit, playbook_id, playbook_state, triage_engine, triage_summary,
                    triage_verdict, triage_next_steps, triage_json,
                    detect_ms, respond_ms, raw_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    alert_id,
                    alert["timestamp"],
                    host,
                    source_ip,
                    event_name,
                    alert["process_name"],
                    alert["pid"],
                    alert["user_id"],
                    alert["return_value"],
                    alert["ensemble_score"],
                    alert["severity"],
                    alert["risk_score"],
                    alert["primary_technique"],
                    alert["primary_technique_name"],
                    alert["primary_tactic"],
                    1 if alert["ioc_hit"] else 0,
                    pb_res.get("playbook_id"),
                    pb_res.get("state"),
                    triage["engine"],
                    triage["summary"],
                    triage.get("verdict"),
                    json.dumps(triage.get("next_steps") or [], default=str),
                    json.dumps(triage, default=str),
                    detect_ms,
                    respond_ms,
                    json.dumps(alert, default=str),
                ),
            )
            conn.commit()

        self._record_event(event, det_res, enrichment, risk_res, alerted=True, alert=alert, pb_res=pb_res)
        self.audit.log(
            "ai_soar_pipeline",
            "ALERT_CREATED",
            alert_id,
            {
                "severity": alert["severity"],
                "risk_score": alert["risk_score"],
                "technique": alert["primary_technique"],
                "playbook_state": pb_res.get("state"),
                "detect_ms": detect_ms,
                "respond_ms": respond_ms,
            },
        )
        return {"alerted": True, "alert": alert}

    def _record_event(self, event, det_res, enrichment, risk_res, alerted, alert=None, pb_res=None) -> None:
        details = event.get("details", {}) or {}
        args = details.get("args", [])
        args = args if isinstance(args, list) else []
        path, addr, port = summarize_args(args)
        triage = (alert or {}).get("triage", {}) or {}
        pb = pb_res or {} if alerted else {}
        self._event_log.append(
            {
                "ts": float(event.get("timestamp", time.time())),
                "host": str(details.get("hostName", event.get("source_ip", "unknown"))),
                "source_ip": str(event.get("source_ip", "unknown")),
                "process": str(details.get("processName", "unknown")),
                "pid": int(details.get("processId", 0) or 0),
                "user_id": int(details.get("userId", -1) if details.get("userId") is not None else -1),
                "event_name": str(details.get("eventName", "unknown")),
                "path": path,
                "addr": addr,
                "port": port,
                "return_value": int(details.get("returnValue", 0) or 0),
                "args": args,
                "score": det_res["ensemble"],
                "detection": det_res,
                "risk_score": risk_res["risk_score"],
                "risk_factors": risk_res["factors"],
                "severity": risk_res["severity"],
                "alerted": bool(alerted),
                "alert_id": (alert or {}).get("alert_id"),
                "technique": enrichment["primary_technique"],
                "technique_name": enrichment["primary_technique_name"],
                "tactic": enrichment["primary_tactic"],
                "ioc_hit": bool(enrichment["ioc_hit"]),
                "ioc_matches": enrichment["ioc_matches"],
                "playbook_id": pb.get("playbook_id"),
                "playbook_state": pb.get("state"),
                "triage_summary": triage.get("summary"),
                "triage_engine": triage.get("engine"),
                "triage_verdict": triage.get("verdict"),
                "triage_what_happened": triage.get("what_happened"),
                "triage_next_steps": triage.get("next_steps") or [],
                "triage": triage,
            }
        )
        if len(self._event_log) > self._event_log_max:
            self._event_log = self._event_log[-self._event_log_max:]

    def _mitre_usage(self) -> dict:
        usage = {tid: {"events": 0, "alerts": 0, "apps": {}, "recent": []} for tid in MITRE_CATALOG}

        def bucket(tid: str) -> dict:
            if tid not in usage:
                usage[tid] = {"events": 0, "alerts": 0, "apps": {}, "recent": []}
            return usage[tid]

        def add_app(u: dict, proc: str, host: str, event_name: str, alerted: bool, ts: float) -> None:
            app = u["apps"].setdefault(
                proc,
                {"name": proc, "events": 0, "alerts": 0, "hosts": [], "syscalls": {}, "last_seen": ts},
            )
            app["events"] += 1
            if alerted:
                app["alerts"] += 1
            if host and host not in app["hosts"]:
                app["hosts"].append(host)
            app["syscalls"][event_name] = app["syscalls"].get(event_name, 0) + 1
            app["last_seen"] = max(float(app["last_seen"]), ts)

        def add_recent(u: dict, entry: dict) -> None:
            if len(u["recent"]) < 20:
                u["recent"].append(entry)

        for e in self.list_events(1000):
            tid = str(e.get("technique") or "")
            if not tid or tid == "UNKNOWN":
                continue
            ts = float(e.get("ts") or 0.0)
            proc = str(e.get("process") or "unknown")
            host = str(e.get("host") or "unknown")
            evt = str(e.get("event_name") or "unknown")
            alerted = bool(e.get("alerted"))
            u = bucket(tid)
            u["events"] += 1
            if alerted:
                u["alerts"] += 1
            add_app(u, proc, host, evt, alerted, ts)
            add_recent(
                u,
                {
                    "ts": ts,
                    "process": proc,
                    "host": host,
                    "event_name": evt,
                    "severity": e.get("severity"),
                    "risk_score": e.get("risk_score"),
                    "alert_id": e.get("alert_id"),
                    "alerted": alerted,
                },
            )

        # Saved alerts can list more than one technique for the same event.
        for a in self.list_alerts(200):
            primary = a.get("primary_technique")
            ts = float(a.get("timestamp") or 0.0)
            proc = str(a.get("process_name") or "unknown")
            host = str(a.get("host") or "unknown")
            evt = str(a.get("event_name") or "unknown")
            for t in a.get("mitre_techniques") or []:
                tid = str(t.get("id") or "")
                if not tid or tid == primary or tid == "UNKNOWN":
                    continue
                u = bucket(tid)
                u["alerts"] += 1
                add_app(u, proc, host, evt, True, ts)
                add_recent(
                    u,
                    {
                        "ts": ts,
                        "process": proc,
                        "host": host,
                        "event_name": evt,
                        "severity": a.get("severity"),
                        "risk_score": a.get("risk_score"),
                        "alert_id": a.get("alert_id"),
                        "alerted": True,
                    },
                )
        return usage

    def mitre_list(self) -> list[dict]:
        usage = self._mitre_usage()
        items = []
        seen = set()
        for tid in MITRE_CATALOG:
            item = technique_details(tid)
            u = usage.get(tid, {"events": 0, "alerts": 0, "apps": {}, "recent": []})
            apps = sorted(u["apps"].values(), key=lambda x: (-x["events"], x["name"]))
            item.update({"events": u["events"], "alerts": u["alerts"], "apps": apps})
            items.append(item)
            seen.add(tid)
        for tid, u in usage.items():
            if tid in seen:
                continue
            item = technique_details(tid)
            apps = sorted(u["apps"].values(), key=lambda x: (-x["events"], x["name"]))
            item.update({"events": u["events"], "alerts": u["alerts"], "apps": apps})
            items.append(item)
        return items

    def mitre_detail(self, tid: str) -> dict:
        key = str(tid or "UNKNOWN")
        usage = self._mitre_usage().get(key, {"events": 0, "alerts": 0, "apps": {}, "recent": []})
        base = technique_details(key)
        if key == "UNKNOWN":
            base["name"] = "Unmapped Activity"
            base["description"] = "No MITRE ATT&CK rule matched these events."
            base["detection"] = "The event syscall and context did not match any local technique rule."
            base["url"] = "https://attack.mitre.org/"
        apps = sorted(usage["apps"].values(), key=lambda x: (-x["events"], x["name"]))
        base.update(
            {
                "events": usage["events"],
                "alerts": usage["alerts"],
                "apps": apps,
                "recent_events": usage["recent"][:20],
            }
        )
        return base

    def list_events(self, limit: int = 300) -> list[dict]:
        """Return recent analyzed event summaries, newest first."""
        return list(reversed(self._event_log))[:limit]

    def list_alerts(self, limit: int = 100) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute("SELECT raw_json FROM alerts ORDER BY ts DESC LIMIT ?", (limit,)).fetchall()
        return [json.loads(r["raw_json"]) for r in rows]

    def reset_demo_state(self) -> dict:
        """Clear runtime alerts, actions, approvals, and counters for a fresh demo run."""
        with self._connect() as conn:
            for tbl in ("alerts", "metrics_counters", "playbook_runs", "approvals", "blocked_ips", "isolated_hosts", "tickets", "terminated_pids"):
                conn.execute(f"DELETE FROM {tbl}")
            conn.commit()
        self._burst_counts.clear()
        self._event_log.clear()
        self.playbook_engine._cooldowns.clear()
        self.detector._host_buffers.clear()
        self.detector._host_last_ts.clear()
        self.audit.log("system", "DEMO_STATE_RESET", "pipeline", {"status": "cleared"})
        return {"ok": True, "message": "Runtime demo state cleared (audit chain preserved)."}

    def get_metrics(self) -> dict:
        with self._connect() as conn:
            counters = {r["key"]: r["val"] for r in conn.execute("SELECT key, val FROM metrics_counters").fetchall()}
            agg = conn.execute(
                """
                SELECT
                    COUNT(*) as total_alerts,
                    AVG(detect_ms) as avg_detect_ms,
                    AVG(respond_ms) as avg_respond_ms,
                    SUM(CASE WHEN playbook_state = 'SUPPRESSED' THEN 1 ELSE 0 END) as suppressed_alerts,
                    SUM(CASE WHEN playbook_state = 'RESOLVED' THEN 1 ELSE 0 END) as resolved_alerts,
                    SUM(CASE WHEN playbook_state = 'AWAITING_APPROVAL' THEN 1 ELSE 0 END) as awaiting_approval
                FROM alerts
                """
            ).fetchone()
            by_sev = dict(
                conn.execute("SELECT severity, COUNT(*) FROM alerts GROUP BY severity").fetchall()
            )
            by_tech = dict(
                conn.execute("SELECT primary_technique, COUNT(*) FROM alerts GROUP BY primary_technique ORDER BY COUNT(*) DESC LIMIT 10").fetchall()
            )

        events_total = int(counters.get("events_processed", 0))
        alerts_total = int(agg["total_alerts"] or 0)
        suppressed = int(agg["suppressed_alerts"] or 0)
        state = self.connectors.get_state_summary()
        integrity = self.audit.verify_integrity()

        return {
            "events_processed": events_total,
            "total_alerts": alerts_total,
            "suppressed_alerts": suppressed,
            "resolved_alerts": int(agg["resolved_alerts"] or 0),
            "awaiting_approval": int(agg["awaiting_approval"] or 0),
            "alert_compression_ratio": round(events_total / max(1, alerts_total - suppressed), 2) if alerts_total else 0.0,
            "mttd_ms": round(float(agg["avg_detect_ms"] or 0.0), 3),
            "mttr_ms": round(float(agg["avg_respond_ms"] or 0.0), 3),
            "severity_breakdown": by_sev,
            "top_mitre_techniques": by_tech,
            "blocked_ips_count": len(state["blocked_ips"]),
            "isolated_hosts_count": len(state["isolated_hosts"]),
            "tickets_count": len(state["tickets"]),
            "pending_approvals_count": len(self.playbook_engine.list_approvals(status="PENDING")),
            "audit_integrity": integrity,
            "detector_engine": "local-hybrid-numpy" if self.detector.mean is not None else "heuristic-untrained",
            "detector_model_active": self.detector.mean is not None,
            "detector_model_path": str(config.LOCAL_MODEL_PATH),
            "detector_status": "live-model" if self.detector.mean is not None else "heuristic-fallback",
            "llm_backend": self.llm_triage.detect_backend(),
            "ollama_available": self.llm_triage.is_available(),
            "ollama_model": self.llm_triage.model,
            "dry_run": self.connectors.dry_run,
            "playbooks_loaded": len(self.playbook_engine.playbooks),
            "iocs_loaded": len(self.enricher.ioc_ips) + len(self.enricher.ioc_domains) + len(self.enricher.ioc_hashes),
        }
