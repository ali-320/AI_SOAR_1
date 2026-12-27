import json
import os
from datetime import datetime, timezone

import requests

from soar import config


def _iso_time(ts) -> str:
    try:
        return datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (TypeError, ValueError, OSError):
        return "unknown time"


def _verdict(alert: dict) -> str:
    """Return TRUE_POSITIVE, UNCLEAR or FALSE_POSITIVE from the verified signals."""
    scores = alert.get("model_scores") or {}
    is_malicious = scores.get("is_malicious")
    if is_malicious is None:
        is_malicious = float(alert.get("ensemble_score", 0.0) or 0.0) >= float(scores.get("threshold", 0.5) or 0.5)
    if alert.get("ioc_hit") or is_malicious:
        return "TRUE_POSITIVE"
    if float(alert.get("risk_score", 0.0) or 0.0) >= config.SEVERITY_THRESHOLDS["MEDIUM"]:
        return "UNCLEAR"
    return "FALSE_POSITIVE"


def _next_steps(alert: dict, verdict: str) -> list[str]:
    if verdict == "FALSE_POSITIVE":
        return ["Close the alert as a false positive.", "Tune detection thresholds if this repeats."]
    severity = str(alert.get("severity", "LOW")).upper()
    host = str(alert.get("host", "unknown"))
    source_ip = str(alert.get("source_ip", "unknown"))
    steps: list[str] = []
    if verdict == "UNCLEAR":
        steps.append("Review the raw evidence before any containment.")
    if severity == "CRITICAL":
        steps.extend(
            [
                f"Isolate host {host}.",
                "Escalate to a Tier-2 analyst.",
                "Review the pending approval for process termination.",
            ]
        )
    elif severity == "HIGH":
        steps.extend(
            [
                f"Block source IP {source_ip} for the playbook cooldown.",
                "Open an incident ticket.",
                "Escalate to a Tier-2 analyst.",
            ]
        )
    elif severity == "MEDIUM":
        steps.extend(
            [
                f"Monitor host {host} telemetry.",
                "Correlate follow-up syscalls on this host.",
                "Escalate if more alerts fire.",
            ]
        )
    else:
        steps.extend([f"Monitor host {host}.", "Close the alert if no follow-up activity occurs."])
    return steps


def _build_structured(alert: dict) -> dict:
    """Build the deterministic, grounded fields of the triage record."""
    severity = str(alert.get("severity", "LOW"))
    host = str(alert.get("host", "unknown"))
    source_ip = str(alert.get("source_ip", "unknown"))
    process = str(alert.get("process_name", "unknown"))
    pid = alert.get("pid", 0)
    user_id = alert.get("user_id", -1)
    syscall = str(alert.get("event_name", "unknown"))
    ret_val = alert.get("return_value", 0)
    alert_id = str(alert.get("alert_id", "unknown"))
    fired_at = _iso_time(alert.get("timestamp"))
    tactic = str(alert.get("primary_tactic", "Unknown"))
    tid = str(alert.get("primary_technique", "UNKNOWN"))
    tname = str(alert.get("primary_technique_name", "Unmapped Activity"))
    risk = float(alert.get("risk_score", 0.0) or 0.0)
    ensemble = float(alert.get("ensemble_score", 0.0) or 0.0)
    ioc_matches = alert.get("ioc_matches") or []
    args = alert.get("args") or []
    scores = alert.get("model_scores") or {}

    verdict = _verdict(alert)
    steps = _next_steps(alert, verdict)

    err_note = ""
    if isinstance(ret_val, int) and ret_val < 0:
        err_note = f" and the syscall returned errno {ret_val}"
    ioc_note = f" with {len(ioc_matches)} IOC match(es)" if alert.get("ioc_hit") else ""

    what_happened = (
        f"{severity} alert {alert_id} fired at {fired_at} when syscall '{syscall}' "
        f"from process '{process}' (PID {pid}, user ID {user_id}) on host {host}{err_note}"
        f"{ioc_note}. It was mapped to {tactic} / {tid} ({tname}) "
        f"with risk {risk:.1f}/100 and ensemble score {ensemble:.2f}."
    )

    file_hashes = [m.get("value") for m in ioc_matches if isinstance(m, dict) and m.get("type") == "hash"]
    evidence = {
        "host": host,
        "source_ip": source_ip,
        "process": process,
        "pid": pid,
        "syscall": syscall,
        "return_value": ret_val,
        "args": [
            f"{a.get('name', '')}={a.get('value', '')}" for a in args if isinstance(a, dict)
        ],
        "ioc_hit": bool(alert.get("ioc_hit")),
        "ioc_matches": ioc_matches,
        "file_hashes": file_hashes,
        "ensemble_score": ensemble,
        "threshold": scores.get("threshold"),
        "is_malicious": scores.get("is_malicious"),
        "risk_score": risk,
        "risk_factors": alert.get("risk_factors") or {},
    }

    return {
        "verdict": verdict,
        "severity": severity,
        "what_happened": what_happened,
        "affected": {
            "host": host,
            "user_id": user_id,
            "process": process,
            "pid": pid,
            "source_ip": source_ip,
        },
        "evidence": evidence,
        "attack": {
            "tactic": tactic,
            "technique_id": tid,
            "technique_name": tname,
            "techniques": alert.get("mitre_techniques") or [],
        },
        "next_steps": steps,
        "recommended_action": steps[0] if steps else "",
        "alert_time": fired_at,
    }


class LocalLLMTriage:
    """Grounded local open-source LLM triage supporting both Ollama and llama.cpp server.

    Key architectural safeguard (backed by empirical benchmark in results/open_source_llm_benchmark.json):
    - Detection verdicts and MITRE ATT&CK technique IDs come from the ML detector + STIX enricher.
    - The local LLM (e.g., Cisco Foundation-Sec-8B-Instruct, Qwen2.5-3B-Instruct, or llama.cpp GGUF)
      acts strictly as a grounded SOC analyst narrator explaining the already-verified alert and
      recommended containment steps — preventing small-LLM verdict hallucination.
    - Falls back cleanly to zero-latency deterministic triage if no local LLM server is running.
    - Structured triage fields (verdict, severity, what_happened, affected, evidence, attack,
      next_steps) are always built from verified data, with or without an LLM.
    """

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
        llama_server_url: str | None = None,
    ):
        self.base_url = (base_url or config.OLLAMA_URL).rstrip("/")
        self.llama_server_url = (llama_server_url or os.getenv("LLAMA_SERVER_URL", "http://127.0.0.1:18088")).rstrip("/")
        self.model = model or config.OLLAMA_MODEL
        self.timeout = timeout or config.OLLAMA_TIMEOUT_SEC
        self._backend_cache: str | None = None  # "ollama" | "llama_cpp" | "none"

    def detect_backend(self, force_refresh: bool = False) -> str:
        if self._backend_cache is not None and not force_refresh:
            return self._backend_cache
        # 1) Prefer Ollama if running
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=1.0, proxies={"http": None, "https": None})
            if r.status_code == 200:
                self._backend_cache = "ollama"
                return "ollama"
        except Exception:
            pass
        # 2) Fallback to local llama.cpp OpenAI-compatible server (e.g., llama-server.exe)
        try:
            r = requests.get(f"{self.llama_server_url}/health", timeout=1.0, proxies={"http": None, "https": None})
            if r.status_code == 200:
                self._backend_cache = "llama_cpp"
                return "llama_cpp"
        except Exception:
            pass
        self._backend_cache = "none"
        return "none"

    def is_available(self, force_refresh: bool = False) -> bool:
        return self.detect_backend(force_refresh=force_refresh) != "none"

    def _build_grounded_prompt(self, alert: dict, structured: dict) -> str:
        grounded = {
            "alert_time": structured["alert_time"],
            "verdict": structured["verdict"],
            "severity": alert.get("severity"),
            "risk_score": alert.get("risk_score"),
            "ensemble_score": alert.get("ensemble_score"),
            "host": alert.get("host"),
            "user_id": alert.get("user_id"),
            "source_ip": alert.get("source_ip"),
            "process": alert.get("process_name"),
            "pid": alert.get("pid"),
            "syscall": alert.get("event_name"),
            "return_value": alert.get("return_value"),
            "args": structured["evidence"]["args"],
            "mitre_id": alert.get("primary_technique"),
            "mitre_name": alert.get("primary_technique_name"),
            "tactic": alert.get("primary_tactic"),
            "ioc_hit": alert.get("ioc_hit"),
            "ioc_matches": alert.get("ioc_matches") or [],
            "next_steps": structured["next_steps"],
        }
        return (
            "You are a Tier-2 SOC Analyst. The detection engine has ALREADY verified this alert. "
            "Do NOT contradict the verdict, severity, or MITRE technique ID. Write a 3-sentence "
            "executive summary: (1) what happened and when, (2) which host, user, process and "
            "indicators are affected, and (3) the top containment priority. Use only the given data.\n"
            f"Verified Alert: {json.dumps(grounded)}"
        )

    def _summary_template(self, alert: dict, structured: dict) -> str:
        tid = alert.get("primary_technique", "UNKNOWN")
        tname = alert.get("primary_technique_name", "Unmapped Activity")
        tactic = alert.get("primary_tactic", "Unknown")
        host = alert.get("host", "unknown")
        proc = alert.get("process_name", "unknown")
        user_id = alert.get("user_id", -1)
        ret_val = alert.get("return_value", 0)
        ioc = f" + {len(alert.get('ioc_matches') or [])} STIX/MISP IOC match(es)" if alert.get("ioc_hit") else ""
        err_note = f" (syscall returned errno {ret_val})" if isinstance(ret_val, int) and ret_val < 0 else ""
        action = structured["recommended_action"] or "Monitor host telemetry and correlate follow-up syscalls."
        return (
            f"[{structured['verdict']} | {alert.get('severity', 'LOW')}] At {structured['alert_time']}, "
            f"syscall '{alert.get('event_name', 'unknown')}' from process '{proc}' (user ID {user_id}) "
            f"on {host}{err_note}{ioc} was mapped to {tactic} / {tid} ({tname}) "
            f"(ensemble={alert.get('ensemble_score', 0):.2f}, risk={alert.get('risk_score', 0):.1f}/100). "
            f"Recommended: {action}"
        )

    def triage(self, alert: dict, allow_network: bool = True) -> dict:
        """Generate a structured triage record plus a concise analyst summary."""
        structured = _build_structured(alert)
        base = {"engine": "deterministic-fallback", "used_llm": False, **structured}
        base["summary"] = self._summary_template(alert, structured)

        if not allow_network:
            return base

        backend = self.detect_backend()
        prompt = self._build_grounded_prompt(alert, structured)
        if backend == "ollama":
            try:
                res = requests.post(
                    f"{self.base_url}/api/generate",
                    json={"model": self.model, "prompt": prompt, "stream": False},
                    timeout=self.timeout,
                    proxies={"http": None, "https": None},
                )
                if res.status_code == 200:
                    text = res.json().get("response", "").strip()
                    if text:
                        base.update({"engine": f"ollama:{self.model}", "summary": text, "used_llm": True})
                        return base
            except Exception:
                pass
        elif backend == "llama_cpp":
            try:
                res = requests.post(
                    f"{self.llama_server_url}/v1/chat/completions",
                    json={
                        "model": self.model,
                        "messages": [
                            {"role": "system", "content": "You are a concise Tier-2 SOC Analyst."},
                            {"role": "user", "content": prompt},
                        ],
                        "temperature": 0.2,
                        "max_tokens": 160,
                    },
                    timeout=self.timeout,
                    proxies={"http": None, "https": None},
                )
                if res.status_code == 200:
                    text = res.json()["choices"][0]["message"]["content"].strip()
                    if text:
                        base.update({"engine": f"llama.cpp:{self.model}", "summary": text, "used_llm": True})
                        return base
            except Exception:
                pass
        return base
