"""Build the system activity view used by the 3D map and drill-down panels."""

from __future__ import annotations

import ipaddress
import os
import platform
import time
from collections import Counter

try:  # optional: real CPU / memory / disk usage
    import psutil
except Exception:  # pragma: no cover - psutil is optional
    psutil = None

NETWORK_EVENTS = {"connect", "socket", "bind", "listen", "accept", "accept4"}
FILE_EVENTS = {"open", "openat", "access", "faccessat", "chmod", "fchmod", "fchownat", "lchown", "unlink", "unlinkat", "stat", "fstat"}
SEVERITY_RANK = {"LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}


def _is_external_ip(value) -> bool:
    if not value:
        return False
    try:
        ip = ipaddress.ip_address(str(value).strip())
    except ValueError:
        return False
    return not (ip.is_private or ip.is_loopback or ip.is_unspecified or ip.is_link_local or ip.is_multicast)


def _as_int(value) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _slug(text: str) -> str:
    return "".join(ch if ch.isalnum() else "-" for ch in str(text)).strip("-")[:80]


def summarize_args(args) -> tuple[str | None, str | None, str | None]:
    """Extract (path, ip address, port) from BETH syscall args."""
    path = None
    addr = None
    port = None
    for a in args if isinstance(args, list) else []:
        if not isinstance(a, dict):
            continue
        name = str(a.get("name", "")).lower()
        val = str(a.get("value", "")).strip()
        if not val:
            continue
        if path is None and (name in {"pathname", "path", "file"} or val.startswith("/")):
            path = val
        if addr is None and (name in {"addr", "address", "ip", "dest", "daddr"} or _is_external_ip(val) or _looks_like_ip(val)):
            if _looks_like_ip(val):
                addr = val
        if port is None and name in {"port", "dport", "sport"} and val.isdigit():
            port = val
    return path, addr, port


def _looks_like_ip(value: str) -> bool:
    try:
        ipaddress.ip_address(value)
        return True
    except ValueError:
        return False


def alerts_to_events(alerts: list[dict]) -> list[dict]:
    """Rebuild event summaries from saved alert rows (used after a server restart)."""
    out = []
    for a in alerts:
        path, addr, port = summarize_args(a.get("args") or [])
        pb = a.get("playbook") or {}
        triage = a.get("triage") or {}
        out.append(
            {
                "ts": a.get("timestamp"),
                "host": a.get("host"),
                "source_ip": a.get("source_ip"),
                "process": a.get("process_name") or "unknown",
                "pid": a.get("pid"),
                "user_id": a.get("user_id"),
                "event_name": a.get("event_name"),
                "path": path,
                "addr": addr,
                "port": port,
                "return_value": a.get("return_value"),
                "args": a.get("args") or [],
                "score": a.get("ensemble_score"),
                "detection": a.get("model_scores") or {},
                "risk_score": a.get("risk_score"),
                "risk_factors": a.get("risk_factors") or {},
                "severity": a.get("severity") or "LOW",
                "alerted": True,
                "alert_id": a.get("alert_id"),
                "technique": a.get("primary_technique") or "UNKNOWN",
                "technique_name": a.get("primary_technique_name") or "Unmapped Activity",
                "tactic": a.get("primary_tactic") or "Unknown",
                "ioc_hit": bool(a.get("ioc_hit")),
                "ioc_matches": a.get("ioc_matches") or [],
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
    return out


def _system_usage() -> dict:
    info = {
        "hostname": platform.node() or "local-host",
        "os": f"{platform.system()} {platform.release()}".strip(),
        "python": platform.python_version(),
        "cpu_percent": None,
        "memory_percent": None,
        "memory_used_gb": None,
        "memory_total_gb": None,
        "disk_percent": None,
        "disk_used_gb": None,
        "disk_total_gb": None,
        "uptime_seconds": None,
        "process_count": None,
        "usage_source": "unavailable",
    }
    if psutil is not None:
        try:
            vm = psutil.virtual_memory()
            du = psutil.disk_usage(os.path.abspath(os.sep))
            info.update(
                {
                    "cpu_percent": round(psutil.cpu_percent(interval=0.05), 1),
                    "memory_percent": round(vm.percent, 1),
                    "memory_used_gb": round(vm.used / 1e9, 1),
                    "memory_total_gb": round(vm.total / 1e9, 1),
                    "disk_percent": round(du.percent, 1),
                    "disk_used_gb": round(du.used / 1e9, 1),
                    "disk_total_gb": round(du.total / 1e9, 1),
                    "uptime_seconds": int(max(0, time.time() - psutil.boot_time())),
                    "process_count": len(psutil.pids()),
                    "usage_source": "psutil",
                }
            )
        except Exception:
            pass
    return info


def _bump_sev(current: str | None, new: str | None) -> str | None:
    if not new:
        return current
    if not current or SEVERITY_RANK.get(new, 0) > SEVERITY_RANK.get(current, 0):
        return new
    return current


def build_system_view(events: list[dict], metrics: dict) -> dict:
    """Aggregate processed events into the 3D system map and drill-down data."""
    apps: dict[str, dict] = {}
    files: dict[str, dict] = {}
    ips: dict[str, dict] = {}
    connections: dict[tuple[str, str], dict] = {}
    hosts: set[str] = set()
    tone = 0

    normalized: list[dict] = []
    for raw in events:
        e = dict(raw)
        if e.get("path") is None and e.get("addr") is None:
            path, addr, port = summarize_args(e.get("args") or [])
            e.setdefault("path", path)
            if not e.get("addr"):
                e["addr"] = addr
            if not e.get("port"):
                e["port"] = port
        tone += 1
        e["id"] = e.get("alert_id") or f"evt-{tone}"
        normalized.append(e)

        proc = str(e.get("process") or "unknown")
        app_id = f"app-{_slug(proc)}"
        host = str(e.get("host") or "unknown")
        source_ip = str(e.get("source_ip") or "unknown")
        event_name = str(e.get("event_name") or "unknown")
        alerted = bool(e.get("alerted"))
        severity = e.get("severity")
        ts = float(e.get("ts") or 0.0)
        path = e.get("path")
        addr = e.get("addr")
        port = e.get("port")
        if host and host != "unknown":
            hosts.add(host)

        app = apps.setdefault(
            app_id,
            {
                "id": app_id,
                "name": proc,
                "hosts": set(),
                "pids": set(),
                "user_ids": set(),
                "event_count": 0,
                "alert_count": 0,
                "events_by_name": Counter(),
                "files": set(),
                "ips": set(),
                "alert_ids": [],
                "max_severity": None,
                "max_risk": 0.0,
                "max_score": 0.0,
                "last_seen": ts,
                "first_seen": ts,
                "techniques": set(),
                "triage_summaries": [],
            },
        )
        app["event_count"] += 1
        app["events_by_name"][event_name] += 1
        app["hosts"].add(host)
        if e.get("pid") not in (None, 0):
            app["pids"].add(_as_int(e.get("pid")))
        if e.get("user_id") not in (None, -1):
            app["user_ids"].add(_as_int(e.get("user_id")))
        app["last_seen"] = max(app["last_seen"], ts)
        app["first_seen"] = min(app["first_seen"], ts)
        app["max_score"] = max(app["max_score"], float(e.get("score") or 0.0))
        app["max_risk"] = max(app["max_risk"], float(e.get("risk_score") or 0.0))
        if e.get("technique") and e.get("technique") != "UNKNOWN":
            app["techniques"].add(str(e.get("technique")))
        if path:
            app["files"].add(str(path))
        if e.get("triage_summary") and e.get("triage_summary") not in app["triage_summaries"]:
            app["triage_summaries"].append(str(e.get("triage_summary")))
        if alerted:
            app["alert_count"] += 1
            app["max_severity"] = _bump_sev(app["max_severity"], severity)
            if e.get("alert_id") and e.get("alert_id") not in app["alert_ids"]:
                app["alert_ids"].append(e.get("alert_id"))

        # External IP connections (inbound source IP, outbound connect target)
        link_ips: list[tuple[str, str]] = []
        if _is_external_ip(source_ip):
            link_ips.append((source_ip, "inbound"))
        if _is_external_ip(addr) and str(addr) != source_ip:
            link_ips.append((str(addr), "outbound"))
        for ip, direction in link_ips:
            ip_id = f"ip-{_slug(ip)}"
            app["ips"].add(ip)
            ip_entry = ips.setdefault(
                ip_id,
                {
                    "id": ip_id,
                    "ip": ip,
                    "apps": set(),
                    "hosts": set(),
                    "event_count": 0,
                    "alert_count": 0,
                    "is_ioc": False,
                    "directions": set(),
                    "ports": set(),
                    "last_seen": ts,
                    "max_severity": None,
                    "events_by_name": Counter(),
                },
            )
            ip_entry["apps"].add(proc)
            ip_entry["hosts"].add(host)
            ip_entry["event_count"] += 1
            ip_entry["events_by_name"][event_name] += 1
            ip_entry["directions"].add(direction)
            if port:
                ip_entry["ports"].add(str(port))
            if e.get("ioc_hit"):
                ip_entry["is_ioc"] = True
            ip_entry["last_seen"] = max(ip_entry["last_seen"], ts)
            if alerted:
                ip_entry["alert_count"] += 1
                ip_entry["max_severity"] = _bump_sev(ip_entry["max_severity"], severity)

            conn = connections.setdefault(
                (ip, proc),
                {
                    "id": f"conn-{_slug(proc)}-{_slug(ip)}",
                    "ip": ip,
                    "app": proc,
                    "apps": set(),
                    "hosts": set(),
                    "directions": set(),
                    "ports": set(),
                    "event_count": 0,
                    "alert_count": 0,
                    "is_ioc": False,
                    "last_seen": ts,
                    "max_severity": None,
                },
            )
            conn["apps"].add(proc)
            conn["hosts"].add(host)
            conn["directions"].add(direction)
            conn["event_count"] += 1
            if port:
                conn["ports"].add(str(port))
            if e.get("ioc_hit"):
                conn["is_ioc"] = True
            conn["last_seen"] = max(conn["last_seen"], ts)
            if alerted:
                conn["alert_count"] += 1
                conn["max_severity"] = _bump_sev(conn["max_severity"], severity)

        # File activity
        if path:
            path = str(path)
            file_id = f"file-{_slug(path)}"
            fe = files.setdefault(
                file_id,
                {
                    "id": file_id,
                    "path": path,
                    "apps": set(),
                    "hosts": set(),
                    "event_count": 0,
                    "alert_count": 0,
                    "events_by_name": Counter(),
                    "max_severity": None,
                    "max_risk": 0.0,
                    "last_seen": ts,
                },
            )
            fe["apps"].add(proc)
            fe["hosts"].add(host)
            fe["event_count"] += 1
            fe["events_by_name"][event_name] += 1
            fe["event_count"] += 0
            fe["max_risk"] = max(fe["max_risk"], float(e.get("risk_score") or 0.0))
            fe["last_seen"] = max(fe["last_seen"], ts)
            if alerted:
                fe["alert_count"] += 1
                fe["max_severity"] = _bump_sev(fe["max_severity"], severity)

    # Finalize applications
    app_list = []
    for app in apps.values():
        app_list.append(
            {
                "id": app["id"],
                "name": app["name"],
                "hosts": sorted(app["hosts"]),
                "pids": sorted(app["pids"]),
                "user_ids": sorted(app["user_ids"]),
                "event_count": app["event_count"],
                "alert_count": app["alert_count"],
                "harmless": app["alert_count"] == 0,
                "status": "harmless" if app["alert_count"] == 0 else "alert",
                "events_by_name": dict(app["events_by_name"]),
                "files": sorted(app["files"]),
                "ips": sorted(app["ips"]),
                "alert_ids": app["alert_ids"],
                "max_severity": app["max_severity"],
                "max_risk": round(app["max_risk"], 2),
                "max_score": round(app["max_score"], 4),
                "last_seen": app["last_seen"],
                "first_seen": app["first_seen"],
                "techniques": sorted(app["techniques"]),
                "triage_summaries": app["triage_summaries"][:3],
            }
        )
    app_list.sort(key=lambda a: (-a["event_count"], a["name"]))

    ip_list = []
    for ip in ips.values():
        ip_list.append(
            {
                "id": ip["id"],
                "ip": ip["ip"],
                "apps": sorted(ip["apps"]),
                "hosts": sorted(ip["hosts"]),
                "event_count": ip["event_count"],
                "alert_count": ip["alert_count"],
                "harmless": ip["alert_count"] == 0,
                "is_ioc": ip["is_ioc"],
                "directions": sorted(ip["directions"]),
                "ports": sorted(ip["ports"]),
                "last_seen": ip["last_seen"],
                "max_severity": ip["max_severity"],
                "events_by_name": dict(ip["events_by_name"]),
            }
        )
    ip_list.sort(key=lambda x: (-x["event_count"], x["ip"]))

    file_list = []
    for fe in files.values():
        file_list.append(
            {
                "id": fe["id"],
                "path": fe["path"],
                "apps": sorted(fe["apps"]),
                "hosts": sorted(fe["hosts"]),
                "event_count": fe["event_count"],
                "alert_count": fe["alert_count"],
                "harmless": fe["alert_count"] == 0,
                "events_by_name": dict(fe["events_by_name"]),
                "max_severity": fe["max_severity"],
                "max_risk": round(fe["max_risk"], 2),
                "last_seen": fe["last_seen"],
            }
        )
    file_list.sort(key=lambda x: (-x["event_count"], x["path"]))

    conn_list = []
    for conn in connections.values():
        conn_list.append(
            {
                "id": conn["id"],
                "ip": conn["ip"],
                "app": conn["app"],
                "apps": sorted(conn["apps"]),
                "hosts": sorted(conn["hosts"]),
                "directions": sorted(conn["directions"]),
                "ports": sorted(conn["ports"]),
                "event_count": conn["event_count"],
                "alert_count": conn["alert_count"],
                "harmless": conn["alert_count"] == 0,
                "is_ioc": conn["is_ioc"],
                "last_seen": conn["last_seen"],
                "max_severity": conn["max_severity"],
            }
        )
    conn_list.sort(key=lambda x: (-x["event_count"], x["ip"]))

    # Category totals
    network_events = [
        e
        for e in normalized
        if str(e.get("event_name") or "") in NETWORK_EVENTS or _is_external_ip(e.get("source_ip")) or _is_external_ip(e.get("addr"))
    ]
    file_events = [e for e in normalized if e.get("path")]
    total_alerts = sum(1 for e in normalized if e.get("alerted"))

    categories = [
        {
            "id": "cat-network",
            "key": "network",
            "label": "Network Requests",
            "count": len(network_events),
            "alert_count": sum(1 for e in network_events if e.get("alerted")),
            "harmless": not any(e.get("alerted") for e in network_events),
            "description": "Inbound and outbound connections seen on the monitored hosts.",
            "items": [c["ip"] for c in conn_list[:4]],
        },
        {
            "id": "cat-apps",
            "key": "apps",
            "label": "Local Applications",
            "count": len(app_list),
            "alert_count": sum(1 for e in normalized if e.get("alerted")),
            "harmless": not any(e.get("alerted") for e in normalized),
            "description": "Processes running on the protected system and the syscalls they make.",
            "items": [a["name"] for a in app_list[:6]],
        },
        {
            "id": "cat-files",
            "key": "files",
            "label": "File Activity",
            "count": len(file_events),
            "alert_count": sum(1 for e in file_events if e.get("alerted")),
            "harmless": not any(e.get("alerted") for e in file_events),
            "description": "Files opened, changed or removed by the monitored processes.",
            "items": [f["path"] for f in file_list[:4]],
        },
    ]

    # Links (3D lines and drill-down)
    links = []
    for app in app_list:
        ops = ", ".join(f"{k} x{v}" for k, v in sorted(app["events_by_name"].items(), key=lambda kv: -kv[1]))
        pieces = [f"{app['name']} runs on {', '.join(app['hosts'])}", f"uses the system with {ops}"]
        if app["files"]:
            pieces.append(f"touches {', '.join(app['files'][:4])}")
        if app["ips"]:
            pieces.append(f"connects to {', '.join(app['ips'][:4])}")
        desc = ". ".join(pieces) + "."
        links.append(
            {
                "id": f"link-{app['id']}-system",
                "source": app["id"],
                "target": "system-core",
                "kind": "app-system",
                "app": app["name"],
                "event_count": app["event_count"],
                "alert_count": app["alert_count"],
                "harmless": app["harmless"],
                "ops": app["events_by_name"],
                "files": app["files"],
                "ips": app["ips"],
                "hosts": app["hosts"],
                "max_severity": app["max_severity"],
                "description": desc,
            }
        )
    for conn in conn_list:
        direction = "connects out to" if "outbound" in conn["directions"] else "accepts traffic from"
        port_txt = f" on port {', '.join(conn['ports'])}" if conn["ports"] else ""
        links.append(
            {
                "id": f"link-app-{conn['app']}-{conn['ip']}",
                "source": f"app-{_slug(conn['app'])}",
                "target": f"ip-{_slug(conn['ip'])}",
                "kind": "app-ip",
                "app": conn["app"],
                "ip": conn["ip"],
                "event_count": conn["event_count"],
                "alert_count": conn["alert_count"],
                "harmless": conn["harmless"],
                "is_ioc": conn["is_ioc"],
                "directions": conn["directions"],
                "ports": conn["ports"],
                "hosts": conn["hosts"],
                "max_severity": conn["max_severity"],
                "description": f"{conn['app']} {direction} {conn['ip']}{port_txt} ({conn['event_count']} event(s)).",
            }
        )
    for cat in categories:
        links.append(
            {
                "id": f"link-ai-{cat['id']}",
                "source": "ai-soar",
                "target": cat["id"],
                "kind": "scan",
                "category": cat["key"],
                "event_count": cat["count"],
                "alert_count": cat["alert_count"],
                "harmless": cat["harmless"],
                "description": f"AI-SOAR inspects {cat['count']} item(s) in {cat['label']} and reports "
                + ("no harmful activity." if cat["harmless"] else f"{cat['alert_count']} harmful event(s)."),
            }
        )

    # AI-SOAR agent summary
    harmful = total_alerts
    events_total = int(metrics.get("events_processed", 0) or 0)
    alerts_total = int(metrics.get("total_alerts", 0) or 0)
    if len(normalized) == 0:
        verdict = "Idle - no activity analyzed yet"
    elif harmful == 0:
        verdict = "No harmful activity detected"
    else:
        verdict = f"{harmful} harmful event(s) detected - response handled"

    ai_soar = {
        "id": "ai-soar",
        "label": "AI-SOAR",
        "status": "monitoring",
        "verdict": verdict,
        "events_analyzed": max(len(normalized), int(metrics.get("events_processed", 0) or 0)),
        "session_events": len(normalized),
        "harmful_events": harmful,
        "alerts_total": alerts_total,
        "blocked_ips": int(metrics.get("blocked_ips_count", 0) or 0),
        "pending_approvals": int(metrics.get("pending_approvals_count", 0) or 0),
        "tickets": int(metrics.get("tickets_count", 0) or 0),
        "detector_engine": metrics.get("detector_engine", "unknown"),
        "detector_model_active": bool(metrics.get("detector_model_active", False)),
        "detector_status": metrics.get("detector_status", "heuristic-fallback"),
        "llm_backend": metrics.get("llm_backend", "unknown"),
        "ollama_model": metrics.get("ollama_model", ""),
        "dry_run": bool(metrics.get("dry_run", True)),
        "playbooks_loaded": int(metrics.get("playbooks_loaded", 0) or 0),
        "iocs_loaded": int(metrics.get("iocs_loaded", 0) or 0),
        "events_total": events_total,
        "top_techniques": metrics.get("top_mitre_techniques", {}),
    }

    sys_usage = _system_usage()
    sys_usage["monitored_hosts"] = sorted(hosts)
    sys_usage["label"] = "Protected System"
    sys_usage["id"] = "system-core"
    sys_usage["event_count"] = len(normalized)
    sys_usage["alert_count"] = harmful
    sys_usage["harmless"] = harmful == 0
    sys_usage["app_count"] = len(app_list)

    return {
        "generated_at": time.time(),
        "system": sys_usage,
        "ai_soar": ai_soar,
        "categories": categories,
        "applications": app_list,
        "external_ips": ip_list,
        "files": file_list,
        "connections": conn_list,
        "links": links,
        "events": sorted(normalized, key=lambda e: float(e.get("ts") or 0.0), reverse=True)[:300],
    }
