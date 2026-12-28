"""Built-in simulation scenarios for the AI-SOAR live dashboard.

Each scenario is a short sequence of standardized BETH events. The dashboard
replays the steps one at a time through POST /api/v1/events so charts, stats
and the 3D system map fill over time instead of appearing at once.
"""

from __future__ import annotations


def _ev(
    source_ip: str,
    host: str,
    process: str,
    pid: int,
    ppid: int,
    uid: int,
    mnt_ns: int,
    event_name: str,
    event_id: int,
    ret_val: int,
    args: list[dict],
    stack_depth: int = 0,
) -> dict:
    stack = [140000 + i for i in range(stack_depth)]
    return {
        "source_ip": source_ip,
        "threat_type": "Simulation",
        "details": {
            "hostName": host,
            "processName": process,
            "processId": pid,
            "parentProcessId": ppid,
            "userId": uid,
            "eventId": event_id,
            "eventName": event_name,
            "mountNamespace": mnt_ns,
            "stackAddresses": stack,
            "stackDepth": stack_depth,
            "argsNum": len(args),
            "returnValue": ret_val,
            "args": args,
        },
    }


def _step(offset: float, label: str, expected: str, event: dict) -> dict:
    return {"offset": offset, "label": label, "expected": expected, "event": event}


HOST = "ip-10-100-1-26"
HOST2 = "ip-10-100-1-42"
IOX = "185.100.87.84"
NS_DEFAULT = 4026531840
NS_ATTACK = 4026532200

SCENARIOS: list[dict] = [
    {
        "id": "priv_esc",
        "name": "Privilege Escalation",
        "description": "A local service process escalates to root, dumps /etc/shadow, drops a payload and removes auth logs.",
        "severity_hint": "HIGH / CRITICAL",
        "steps": [
            _step(
                0.0,
                "systemd fstat (benign local application)",
                "benign",
                _ev("10.100.1.26", HOST, "systemd", 520, 1, 1000, NS_DEFAULT, "fstat", 5, 0, [{"name": "fd", "value": "4"}]),
            ),
            _step(
                0.9,
                "nginx accept4 (benign network request)",
                "benign",
                _ev("10.100.1.26", HOST, "nginx", 1120, 1, 1, NS_DEFAULT, "accept4", 288, 0, [{"name": "addrlen", "value": "16"}]),
            ),
            _step(
                1.8,
                "bash setuid to root (privilege escalation)",
                "attack",
                _ev(IOX, HOST, "bash", 2400, 1200, 0, NS_ATTACK, "setuid", 105, 0, [{"name": "uid", "value": "0"}], stack_depth=3),
            ),
            _step(
                2.7,
                "python3 cap_capable CAP_SYS_ADMIN (privilege escalation)",
                "attack",
                _ev(IOX, HOST, "python3", 2510, 2400, 0, NS_ATTACK, "cap_capable", 4000, -1, [{"name": "cap", "value": "CAP_SYS_ADMIN"}], stack_depth=2),
            ),
            _step(
                3.6,
                "cat openat /etc/shadow (credential access)",
                "attack",
                _ev(IOX, HOST, "cat", 2415, 2400, 0, NS_ATTACK, "openat", 257, -13, [{"name": "pathname", "value": "/etc/shadow"}], stack_depth=2),
            ),
            _step(
                4.5,
                "wget execve /tmp/payload.sh from external IP (execution)",
                "attack",
                _ev(
                    IOX,
                    HOST,
                    "wget",
                    2430,
                    2400,
                    0,
                    NS_ATTACK,
                    "execve",
                    59,
                    0,
                    [
                        {"name": "pathname", "value": "/tmp/payload.sh"},
                        {"name": "argv", "value": "http://185.100.87.84/p"},
                    ],
                    stack_depth=2,
                ),
            ),
            _step(
                5.4,
                "bash chmod /tmp/payload.sh (permissions change)",
                "attack",
                _ev(
                    IOX,
                    HOST,
                    "bash",
                    2435,
                    2430,
                    0,
                    NS_ATTACK,
                    "chmod",
                    90,
                    0,
                    [
                        {"name": "pathname", "value": "/tmp/payload.sh"},
                        {"name": "mode", "value": "0755"},
                    ],
                    stack_depth=1,
                ),
            ),
            _step(
                6.3,
                "sh unlinkat /var/log/auth.log (defense evasion)",
                "attack",
                _ev(IOX, HOST, "sh", 2440, 2400, 0, NS_ATTACK, "unlinkat", 263, -2, [{"name": "pathname", "value": "/var/log/auth.log"}], stack_depth=1),
            ),
        ],
    },
    {
        "id": "credential_access",
        "name": "Credential Access",
        "description": "A low-privilege process reads private keys and shadow hashes, then tampers with logs and permissions.",
        "severity_hint": "HIGH",
        "steps": [
            _step(
                0.0,
                "sshd openat libc (benign local application)",
                "benign",
                _ev("10.100.1.26", HOST2, "sshd", 820, 1, 1, NS_DEFAULT, "openat", 257, 0, [{"name": "pathname", "value": "/lib/x86_64-linux-gnu/libc.so.6"}]),
            ),
            _step(
                0.9,
                "cron close (benign local application)",
                "benign",
                _ev("10.100.1.26", HOST2, "cron", 900, 1, 1, NS_DEFAULT, "close", 3, 0, [{"name": "fd", "value": "3"}]),
            ),
            _step(
                1.8,
                "cat openat /etc/shadow (unsecured credentials)",
                "attack",
                _ev("10.100.1.26", HOST2, "cat", 2415, 2400, 1000, NS_ATTACK, "openat", 257, -13, [{"name": "pathname", "value": "/etc/shadow"}], stack_depth=2),
            ),
            _step(
                2.7,
                "scp openat /root/.ssh/id_rsa (private key access)",
                "attack",
                _ev("10.100.1.26", HOST2, "scp", 2422, 2400, 1000, NS_ATTACK, "openat", 257, 0, [{"name": "pathname", "value": "/root/.ssh/id_rsa"}], stack_depth=2),
            ),
            _step(
                3.6,
                "sh unlinkat /var/log/auth.log (indicator removal)",
                "attack",
                _ev("10.100.1.26", HOST2, "sh", 2440, 2400, 0, NS_ATTACK, "unlinkat", 263, -2, [{"name": "pathname", "value": "/var/log/auth.log"}], stack_depth=1),
            ),
            _step(
                4.5,
                "bash chmod /tmp/payload.sh (persistence)",
                "attack",
                _ev("10.100.1.26", HOST2, "bash", 2435, 2400, 0, NS_ATTACK, "chmod", 90, 0, [{"name": "pathname", "value": "/tmp/payload.sh"}, {"name": "mode", "value": "0755"}], stack_depth=1),
            ),
        ],
    },
    {
        "id": "c2_network",
        "name": "C2 Network Connection",
        "description": "A downloader and a shell call out to a known threat-intel IP (185.100.87.84) on port 4444.",
        "severity_hint": "MEDIUM / HIGH",
        "steps": [
            _step(
                0.0,
                "nginx accept4 (benign network request)",
                "benign",
                _ev("10.100.1.26", HOST, "nginx", 1120, 1, 1, NS_DEFAULT, "accept4", 288, 0, [{"name": "addrlen", "value": "16"}]),
            ),
            _step(
                0.9,
                "worker getdents64 (benign local application)",
                "benign",
                _ev("10.100.1.26", HOST, "worker", 1800, 1, 1000, NS_DEFAULT, "getdents64", 217, 0, [{"name": "fd", "value": "5"}]),
            ),
            _step(
                1.8,
                "curl connect 185.100.87.84:4444 (C2 / IOC hit)",
                "attack",
                _ev(HOST, HOST2, "curl", 2450, 2400, 0, NS_DEFAULT, "connect", 42, -111, [{"name": "addr", "value": IOX}, {"name": "port", "value": "4444"}], stack_depth=2),
            ),
            _step(
                2.7,
                "python3 connect 185.100.87.84 (C2 beacon)",
                "attack",
                _ev(HOST, HOST2, "python3", 2510, 2400, 0, NS_ATTACK, "connect", 42, 0, [{"name": "addr", "value": IOX}, {"name": "port", "value": "4444"}], stack_depth=2),
            ),
            _step(
                3.6,
                "wget execve download from 185.100.87.84 (ingress tool transfer)",
                "attack",
                _ev(
                    IOX,
                    HOST2,
                    "wget",
                    2430,
                    2400,
                    0,
                    NS_ATTACK,
                    "execve",
                    59,
                    0,
                    [
                        {"name": "pathname", "value": "/tmp/payload.sh"},
                        {"name": "argv", "value": "http://185.100.87.84/p"},
                    ],
                    stack_depth=2,
                ),
            ),
        ],
    },
    {
        "id": "benign_baseline",
        "name": "Benign Baseline Traffic",
        "description": "Normal daemon and web activity only. AI-SOAR should analyze every event and flag none as harmful.",
        "severity_hint": "CLEAN",
        "steps": [
            _step(
                0.0,
                "systemd fstat (benign)",
                "benign",
                _ev("10.100.1.26", HOST, "systemd", 520, 1, 1000, NS_DEFAULT, "fstat", 5, 0, [{"name": "fd", "value": "4"}]),
            ),
            _step(
                0.8,
                "sshd openat libc (benign)",
                "benign",
                _ev("10.100.1.26", HOST, "sshd", 820, 1, 1, NS_DEFAULT, "openat", 257, 0, [{"name": "pathname", "value": "/lib/x86_64-linux-gnu/libc.so.6"}]),
            ),
            _step(
                1.6,
                "cron close (benign)",
                "benign",
                _ev("10.100.1.26", HOST, "cron", 900, 1, 1, NS_DEFAULT, "close", 3, 0, [{"name": "fd", "value": "3"}]),
            ),
            _step(
                2.4,
                "journald stat (benign)",
                "benign",
                _ev("10.100.1.26", HOST, "journald", 410, 1, 1, NS_DEFAULT, "stat", 4, 0, [{"name": "pathname", "value": "/var/run/systemd/journal"}]),
            ),
            _step(
                3.2,
                "apt-get access sources.list (benign)",
                "benign",
                _ev("10.100.1.26", HOST, "apt-get", 1500, 1, 1000, NS_DEFAULT, "access", 21, 0, [{"name": "pathname", "value": "/etc/apt/sources.list"}]),
            ),
            _step(
                4.0,
                "nginx accept4 (benign network request)",
                "benign",
                _ev("10.100.1.26", HOST, "nginx", 1120, 1, 1, NS_DEFAULT, "accept4", 288, 0, [{"name": "addrlen", "value": "16"}]),
            ),
            _step(
                4.8,
                "worker getdents64 (benign)",
                "benign",
                _ev("10.100.1.26", HOST, "worker", 1800, 1, 1000, NS_DEFAULT, "getdents64", 217, 0, [{"name": "fd", "value": "5"}]),
            ),
        ],
    },
]

SCENARIO_BY_ID = {s["id"]: s for s in SCENARIOS}


def list_scenarios() -> list[dict]:
    """Return scenario metadata and steps for the dashboard."""
    return SCENARIOS


def scenario_events(scenario_id: str, start_ts: float) -> list[dict]:
    """Build timed event payloads for one scenario."""
    sc = SCENARIO_BY_ID.get(scenario_id)
    if sc is None:
        return []
    events = []
    for step in sc["steps"]:
        ev = dict(step["event"])
        ev["timestamp"] = start_ts + float(step["offset"])
        events.append(ev)
    return events


# ---------------------------------------------------------------------------
# Custom simulation menu and builder (used by the dashboard simulation lab)
# ---------------------------------------------------------------------------

CUSTOM_PROGRAMS = [
    {"name": "systemd", "label": "systemd (init / daemon)", "pid": 520, "ppid": 1},
    {"name": "sshd", "label": "sshd (remote login)", "pid": 820, "ppid": 1},
    {"name": "nginx", "label": "nginx (web server)", "pid": 1120, "ppid": 1},
    {"name": "cron", "label": "cron (scheduler)", "pid": 900, "ppid": 1},
    {"name": "journald", "label": "journald (log daemon)", "pid": 410, "ppid": 1},
    {"name": "worker", "label": "worker (background job)", "pid": 1800, "ppid": 1},
    {"name": "apt-get", "label": "apt-get (package manager)", "pid": 1500, "ppid": 1},
    {"name": "bash", "label": "bash (shell)", "pid": 2400, "ppid": 1200},
    {"name": "sh", "label": "sh (POSIX shell)", "pid": 2440, "ppid": 2400},
    {"name": "python3", "label": "python3 (interpreter)", "pid": 2510, "ppid": 2400},
    {"name": "curl", "label": "curl (HTTP client)", "pid": 2450, "ppid": 2400},
    {"name": "wget", "label": "wget (downloader)", "pid": 2430, "ppid": 2400},
    {"name": "scp", "label": "scp (file copy)", "pid": 2422, "ppid": 2400},
    {"name": "cat", "label": "cat (file reader)", "pid": 2415, "ppid": 2400},
    {"name": "nc", "label": "nc (netcat)", "pid": 2460, "ppid": 2400},
]

CUSTOM_ACTIONS = [
    {
        "id": "connect",
        "label": "Network connection — connect (C2 / network)",
        "event_name": "connect",
        "event_id": 42,
        "threat_type": "Network Connection",
        "description": "Create an outbound connection to an IP and port. A new IP appears in the 3D map.",
        "default_return": -111,
        "default_uid": 0,
        "default_path": "",
        "is_attack": True,
    },
    {
        "id": "openat",
        "label": "File / credential access — openat (e.g. /etc/shadow)",
        "event_name": "openat",
        "event_id": 257,
        "threat_type": "File Access",
        "description": "Try to open a sensitive file path such as /etc/shadow or /root/.ssh/id_rsa.",
        "default_return": -13,
        "default_uid": 0,
        "default_path": "/etc/shadow",
        "is_attack": True,
    },
    {
        "id": "execve",
        "label": "Run command / payload — execve",
        "event_name": "execve",
        "event_id": 59,
        "threat_type": "Command Execution",
        "description": "Execute a payload or command path, for example /tmp/payload.sh.",
        "default_return": 0,
        "default_uid": 0,
        "default_path": "/tmp/payload.sh",
        "is_attack": True,
    },
    {
        "id": "setuid",
        "label": "Change user to root — setuid",
        "event_name": "setuid",
        "event_id": 105,
        "threat_type": "Privilege Operation",
        "description": "Set a new user ID. uid 0 means root.",
        "default_return": 0,
        "default_uid": 0,
        "default_path": "",
        "is_attack": True,
    },
    {
        "id": "cap_capable",
        "label": "Request extra capability — cap_capable",
        "event_name": "cap_capable",
        "event_id": 4000,
        "threat_type": "Privilege Operation",
        "description": "Request a Linux capability such as CAP_SYS_ADMIN.",
        "default_return": -1,
        "default_uid": 0,
        "default_path": "",
        "is_attack": True,
    },
    {
        "id": "chmod",
        "label": "Change file permissions — chmod",
        "event_name": "chmod",
        "event_id": 90,
        "threat_type": "File Permission Change",
        "description": "Change permissions on a file path, for example /tmp/payload.sh.",
        "default_return": 0,
        "default_uid": 0,
        "default_path": "/tmp/payload.sh",
        "is_attack": True,
    },
    {
        "id": "unlinkat",
        "label": "Delete file or log — unlinkat",
        "event_name": "unlinkat",
        "event_id": 263,
        "threat_type": "File Deletion",
        "description": "Delete a file or log, for example /var/log/auth.log.",
        "default_return": -2,
        "default_uid": 0,
        "default_path": "/var/log/auth.log",
        "is_attack": True,
    },
    {
        "id": "fstat",
        "label": "Benign local stat — fstat (clean baseline)",
        "event_name": "fstat",
        "event_id": 5,
        "threat_type": "Simulation",
        "description": "A harmless file metadata call used as a clean baseline.",
        "default_return": 0,
        "default_uid": 1000,
        "default_path": "/tmp/benign.txt",
        "is_attack": False,
    },
]

CUSTOM_ACTION_BY_ID = {a["id"]: a for a in CUSTOM_ACTIONS}
CUSTOM_PROGRAM_BY_NAME = {p["name"]: p for p in CUSTOM_PROGRAMS}
CUSTOM_HOSTS = [HOST, HOST2]
CUSTOM_KNOWN_IPS = [IOX]


def list_programs() -> list[dict]:
    return list(CUSTOM_PROGRAMS)


def list_actions() -> list[dict]:
    return list(CUSTOM_ACTIONS)


def custom_options(known_apps: list[str] | None = None, known_hosts: list[str] | None = None, known_ips: list[str] | None = None) -> dict:
    """Return the predefined custom-simulation menus, enriched with session values."""
    existing = []
    for name in known_apps or []:
        if name and name not in existing:
            existing.append(name)
    programs = []
    for name in existing:
        base = CUSTOM_PROGRAM_BY_NAME.get(name, {"pid": 2000 + len(programs), "ppid": 1200})
        programs.append(
            {
                "name": name,
                "label": f"{name} (existing in current session)",
                "pid": base["pid"],
                "ppid": base["ppid"],
                "existing": True,
            }
        )
    for p in CUSTOM_PROGRAMS:
        if p["name"] not in existing:
            programs.append({**p, "existing": False})
    hosts = []
    for h in CUSTOM_HOSTS + list(known_hosts or []):
        if h and h not in hosts:
            hosts.append(h)
    ips = []
    for ip in CUSTOM_KNOWN_IPS + list(known_ips or []):
        if ip and ip not in ips:
            ips.append(ip)
    return {
        "programs": programs,
        "actions": CUSTOM_ACTIONS,
        "hosts": hosts,
        "known_ips": ips,
        "defaults": {"host": HOST, "source_ip": "10.100.1.26", "target_ip": IOX, "port": 4444},
    }


def build_custom_event(spec: dict, now: float | None = None) -> dict:
    """Validate a custom step spec and build a standardized audit event."""
    import ipaddress
    import time

    if not isinstance(spec, dict):
        raise ValueError("Custom step must be a JSON object.")
    action_id = str(spec.get("action") or "connect").strip()
    action = CUSTOM_ACTION_BY_ID.get(action_id)
    if action is None:
        raise ValueError(f"Unknown action: {action_id}")
    program = str(spec.get("program") or "bash").strip()
    if not program:
        raise ValueError("Program is required.")
    if len(program) > 32 or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-" for c in program):
        raise ValueError("Program name has invalid characters.")
    host = str(spec.get("host") or HOST).strip()
    if not host or len(host) > 80:
        raise ValueError("Host is invalid.")
    source_ip = str(spec.get("source_ip") or "10.100.1.26").strip()
    try:
        ipaddress.IPv4Address(source_ip)
    except ValueError:
        raise ValueError("Source IP must be a valid IPv4 address.")

    uid_choice = str(spec.get("uid", "auto"))
    if uid_choice in ("root", "0"):
        uid = 0
    elif uid_choice in ("user", "1000"):
        uid = 1000
    else:
        uid = action["default_uid"]
    ret_val = spec.get("return_value")
    if ret_val is None or ret_val == "":
        ret_val = action["default_return"]
    try:
        ret_val = int(ret_val)
    except (TypeError, ValueError):
        raise ValueError("Return value must be an integer.")

    path = str(spec.get("path") or action["default_path"] or "/tmp/benign.txt").strip()
    if len(path) > 260:
        raise ValueError("File path is too long.")
    args: list[dict] = []
    target_ip = ""
    port = 0

    if action_id == "connect":
        target_ip = str(spec.get("target_ip") or "").strip()
        try:
            ipaddress.IPv4Address(target_ip)
        except ValueError:
            raise ValueError("Target IP must be a valid IPv4 address.")
        try:
            port = int(spec.get("port") or 4444)
        except (TypeError, ValueError):
            raise ValueError("Port must be a number between 1 and 65535.")
        if not 1 <= port <= 65535:
            raise ValueError("Port must be a number between 1 and 65535.")
        args = [{"name": "addr", "value": target_ip}, {"name": "port", "value": str(port)}]
    elif action_id == "openat":
        args = [{"name": "pathname", "value": path}]
    elif action_id == "execve":
        args = [{"name": "pathname", "value": path}]
        argv = str(spec.get("argv") or "").strip()
        if argv:
            args.append({"name": "argv", "value": argv[:260]})
        elif target_ip:
            args.append({"name": "argv", "value": f"http://{target_ip}/p"})
    elif action_id == "setuid":
        args = [{"name": "uid", "value": str(uid)}]
    elif action_id == "cap_capable":
        cap = str(spec.get("cap") or "CAP_SYS_ADMIN").strip()[:40]
        args = [{"name": "cap", "value": cap}]
    elif action_id == "chmod":
        mode = str(spec.get("mode") or "0755").strip()[:12]
        args = [{"name": "pathname", "value": path}, {"name": "mode", "value": mode}]
    elif action_id == "unlinkat":
        args = [{"name": "pathname", "value": path}]
    elif action_id == "fstat":
        args = [{"name": "fd", "value": "4"}]

    # choose PIDs: program defaults, shifted if another program exists
    pdef = CUSTOM_PROGRAM_BY_NAME.get(program, {"pid": 2000 + (abs(hash(program)) % 400), "ppid": 1200})
    pid = int(spec.get("pid") or pdef["pid"])
    ppid = int(spec.get("ppid") or pdef["ppid"])
    is_attack = bool(action["is_attack"])
    mnt_ns = NS_ATTACK if (is_attack and uid == 0) else NS_DEFAULT
    ts = float(now if now is not None else time.time())

    return {
        "timestamp": ts,
        "source_ip": source_ip,
        "threat_type": action["threat_type"],
        "details": {
            "hostName": host,
            "processName": program,
            "processId": pid,
            "parentProcessId": ppid,
            "userId": uid,
            "eventId": int(action["event_id"]),
            "eventName": action["event_name"],
            "mountNamespace": mnt_ns,
            "stackAddresses": [140000, 140001][: (2 if is_attack else 0)],
            "stackDepth": 2 if is_attack else 0,
            "argsNum": len(args),
            "returnValue": ret_val,
            "args": args,
        },
    }
