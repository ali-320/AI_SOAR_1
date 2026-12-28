"""MITRE ATT&CK technique catalogue for the AI-SOAR detector rules.

The live detector maps Linux audit syscalls to these techniques in
``soar/enricher.py``. This catalogue holds the human-readable details used by
the API and the dashboard popup.
"""

from __future__ import annotations


def _url(tid: str) -> str:
    return "https://attack.mitre.org/techniques/" + tid.replace(".", "/") + "/"


MITRE_CATALOG: dict[str, dict] = {
    "T1548": {
        "id": "T1548",
        "name": "Abuse Elevation Control Mechanism",
        "tactic": "Privilege Escalation",
        "description": (
            "Adversaries may bypass permission checks or elevate their privilege level, "
            "for example by changing user IDs or requesting extra capabilities."
        ),
        "detection": "Mapped from setuid/setgid/setreuid/cap_capable syscalls, especially when the process moves to root (uid 0) or runs in an unusual mount namespace.",
    },
    "T1059": {
        "id": "T1059",
        "name": "Command and Scripting Interpreter",
        "tactic": "Execution",
        "description": (
            "Adversaries may run commands or scripts through an interpreter such as a shell, "
            "Python, Perl or a downloader to execute malicious actions."
        ),
        "detection": "Mapped from execve/security_bprm_check when the process or arguments include shells, scripts, curl, wget, nc, python or chmod.",
    },
    "T1552": {
        "id": "T1552",
        "name": "Unsecured Credentials",
        "tactic": "Credential Access",
        "description": (
            "Adversaries may search local files or system locations for credentials, "
            "such as password hashes or private SSH keys, and use them for access."
        ),
        "detection": "Mapped from open/openat/access on sensitive paths such as /etc/shadow, /etc/passwd, /etc/sudoers, id_rsa or authorized_keys.",
    },
    "T1070.004": {
        "id": "T1070.004",
        "name": "Indicator Removal: File Deletion",
        "tactic": "Defense Evasion",
        "description": (
            "Adversaries may delete files or logs to remove evidence of activity "
            "and make tracing or response harder."
        ),
        "detection": "Mapped from unlink/unlinkat when the target is a log or history file such as /var/log/auth.log, syslog, wtmp or bash_history.",
    },
    "T1071": {
        "id": "T1071",
        "name": "Application Layer Protocol",
        "tactic": "Command and Control",
        "description": (
            "Adversaries may communicate with command-and-control servers using common "
            "application protocols so traffic blends into normal network activity."
        ),
        "detection": "Mapped from connect/socket/bind/listen/accept syscalls, especially when the destination is an external IP or a known IOC.",
    },
    "T1222": {
        "id": "T1222",
        "name": "File and Directory Permissions Modification",
        "tactic": "Persistence",
        "description": (
            "Adversaries may change file or directory permissions to make payloads "
            "executable, hide files or keep access after a restart."
        ),
        "detection": "Mapped from chmod/fchmod/fchownat/lchown when the target is /tmp, /dev/shm, /var/tmp, cron or systemd.",
    },
    "T1620": {
        "id": "T1620",
        "name": "Reflective Code Loading",
        "tactic": "Defense Evasion",
        "description": (
            "Adversaries may load code directly into a process memory space or alter "
            "filesystem mounts to evade detection and avoid writing a normal executable to disk."
        ),
        "detection": "Mapped in this project from mount/umount/memfd_create syscalls as a heuristic for in-memory or filesystem-manipulation activity.",
    },
    "T1562": {
        "id": "T1562",
        "name": "Impair Defenses",
        "tactic": "Defense Evasion",
        "description": (
            "Adversaries may disable, stop or change security tools and defenses "
            "so their activity is not seen or blocked."
        ),
        "detection": "Mapped from kill/prctl syscalls as a heuristic for process or defense tampering.",
    },
}

UNKNOWN_TECHNIQUE = {
    "id": "UNKNOWN",
    "name": "Unmapped Activity",
    "tactic": "Unknown",
}


def technique_details(tid: str, fallback_name: str | None = None, fallback_tactic: str | None = None) -> dict:
    """Return catalogue details for a technique ID, with a safe fallback."""
    key = str(tid or "UNKNOWN")
    base = MITRE_CATALOG.get(key)
    if base:
        item = dict(base)
    else:
        item = {
            "id": key,
            "name": fallback_name or UNKNOWN_TECHNIQUE["name"],
            "tactic": fallback_tactic or UNKNOWN_TECHNIQUE["tactic"],
            "description": "This technique ID is not in the local AI-SOAR catalogue.",
            "detection": "No local detection rule description is available.",
        }
    item["url"] = _url(key) if key != "UNKNOWN" else "https://attack.mitre.org/"
    return item


def catalog_items() -> list[dict]:
    """Return every catalogue entry with its reference URL."""
    return [technique_details(tid) for tid in MITRE_CATALOG]
