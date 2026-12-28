import json
import re
from pathlib import Path

from soar import config
from soar.mitre_catalog import technique_details, UNKNOWN_TECHNIQUE

_IPV4_PATTERN = re.compile(r"ipv4-addr:value\s*=\s*'([^']+)'")
_DOMAIN_PATTERN = re.compile(r"domain-name:value\s*=\s*'([^']+)'")
_HASH_PATTERN = re.compile(r"file:hashes\.[^=]+=\s*'([^']+)'")

# Built-in mapping from Linux syscall / BETH context to MITRE ATT&CK Enterprise techniques
MITRE_SYSCALL_RULES = [
    {
        "event_names": {"setuid", "setgid", "setreuid", "setregid", "setfsuid", "setfsgid", "cap_capable"},
        "keywords": (),
        "tactic": "Privilege Escalation",
        "technique_id": "T1548",
        "technique_name": "Abuse Elevation Control Mechanism",
    },
    {
        "event_names": {"execve", "security_bprm_check"},
        "keywords": ("bash", "sh", "python", "perl", "curl", "wget", "nc", "netcat", "chmod"),
        "tactic": "Execution",
        "technique_id": "T1059",
        "technique_name": "Command and Scripting Interpreter",
    },
    {
        "event_names": {"open", "openat", "access", "faccessat", "security_file_open"},
        "keywords": ("/etc/shadow", "/etc/passwd", "id_rsa", "authorized_keys", "/etc/sudoers"),
        "tactic": "Credential Access",
        "technique_id": "T1552",
        "technique_name": "Unsecured Credentials",
    },
    {
        "event_names": {"unlink", "unlinkat", "security_inode_unlink"},
        "keywords": ("/var/log", "auth.log", "syslog", "bash_history", "wtmp", "btmp"),
        "tactic": "Defense Evasion",
        "technique_id": "T1070.004",
        "technique_name": "Indicator Removal: File Deletion",
    },
    {
        "event_names": {"connect", "socket", "bind", "listen", "accept", "accept4"},
        "keywords": (),
        "tactic": "Command and Control",
        "technique_id": "T1071",
        "technique_name": "Application Layer Protocol",
    },
    {
        "event_names": {"chmod", "fchmod", "fchownat", "lchown"},
        "keywords": ("/tmp/", "/dev/shm", "/var/tmp", "cron", "systemd"),
        "tactic": "Persistence",
        "technique_id": "T1222",
        "technique_name": "File and Directory Permissions Modification",
    },
    {
        "event_names": {"mount", "umount", "memfd_create"},
        "keywords": (),
        "tactic": "Defense Evasion",
        "technique_id": "T1620",
        "technique_name": "Reflective Code Loading / Filesystem Manipulation",
    },
    {
        "event_names": {"kill", "prctl"},
        "keywords": (),
        "tactic": "Defense Evasion",
        "technique_id": "T1562",
        "technique_name": "Impair Defenses",
    },
]


class ThreatIntelEnricher:
    """Enriches normalized events with local STIX/MISP IOCs and MITRE ATT&CK techniques."""

    def __init__(self, bundle_paths: list[Path] | None = None):
        self.bundle_paths = bundle_paths or list(config.STIX_BUNDLE_PATHS)
        self.ioc_ips: dict[str, dict] = {}
        self.ioc_domains: dict[str, dict] = {}
        self.ioc_hashes: dict[str, dict] = {}
        self.reload()

    def reload(self) -> int:
        self.ioc_ips.clear()
        self.ioc_domains.clear()
        self.ioc_hashes.clear()
        loaded = 0
        for path in self.bundle_paths:
            if not path.exists():
                continue
            try:
                with open(path, "r", encoding="utf-8") as f:
                    bundle = json.load(f)
                for obj in bundle.get("objects", []):
                    if obj.get("type") != "indicator":
                        continue
                    pattern = obj.get("pattern", "")
                    meta = {
                        "id": obj.get("id", ""),
                        "labels": obj.get("labels", []),
                        "source": path.name,
                    }
                    for ip in _IPV4_PATTERN.findall(pattern):
                        self.ioc_ips[ip] = meta
                        loaded += 1
                    for dom in _DOMAIN_PATTERN.findall(pattern):
                        self.ioc_domains[dom.lower()] = meta
                        loaded += 1
                    for hval in _HASH_PATTERN.findall(pattern):
                        self.ioc_hashes[hval.lower()] = meta
                        loaded += 1
            except Exception:
                continue
        return loaded

    def enrich(self, event: dict) -> dict:
        details = event.get("details", {})
        event_name = str(details.get("eventName", "")).lower()
        proc_name = str(details.get("processName", "")).lower()
        args = details.get("args", [])
        args_text = " ".join(
            f"{a.get('name', '')} {a.get('value', '')}" for a in (args if isinstance(args, list) else [])
        ).lower()
        combined_text = f"{proc_name} {args_text}"

        # 1) MITRE ATT&CK technique mapping
        techniques = []
        seen = set()
        for rule in MITRE_SYSCALL_RULES:
            if event_name not in rule["event_names"]:
                continue
            if rule["keywords"] and not any(kw in combined_text for kw in rule["keywords"]):
                continue
            tid = rule["technique_id"]
            if tid not in seen:
                seen.add(tid)
                details = technique_details(tid, rule["technique_name"], rule["tactic"])
                techniques.append(
                    {
                        "id": tid,
                        "name": details["name"],
                        "tactic": details["tactic"],
                    }
                )

        # Fallback generic mapping for execve/open even without sensitive keyword
        if not techniques and event_name == "execve":
            fallback = technique_details("T1059")
            techniques.append(
                {
                    "id": "T1059",
                    "name": fallback["name"],
                    "tactic": fallback["tactic"],
                }
            )

        # 2) IOC Matching against loaded STIX/MISP bundles
        ioc_matches = []
        source_ip = str(event.get("source_ip", ""))
        if source_ip in self.ioc_ips:
            ioc_matches.append({"type": "ipv4", "value": source_ip, **self.ioc_ips[source_ip]})
        for ip, meta in self.ioc_ips.items():
            if ip in combined_text and ip != source_ip:
                ioc_matches.append({"type": "ipv4", "value": ip, **meta})
        for dom, meta in self.ioc_domains.items():
            if dom in combined_text:
                ioc_matches.append({"type": "domain", "value": dom, **meta})
        for hval, meta in self.ioc_hashes.items():
            if hval in combined_text:
                ioc_matches.append({"type": "hash", "value": hval, **meta})

        return {
            "mitre_techniques": techniques,
            "primary_technique": techniques[0]["id"] if techniques else UNKNOWN_TECHNIQUE["id"],
            "primary_technique_name": techniques[0]["name"] if techniques else UNKNOWN_TECHNIQUE["name"],
            "primary_tactic": techniques[0]["tactic"] if techniques else UNKNOWN_TECHNIQUE["tactic"],
            "ioc_matches": ioc_matches,
            "ioc_hit": len(ioc_matches) > 0,
        }
