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
