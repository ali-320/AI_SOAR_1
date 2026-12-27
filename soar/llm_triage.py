import json
import os

import requests

from soar import config


class LocalLLMTriage:
    """Grounded local open-source LLM triage supporting both Ollama and llama.cpp server.

    Key architectural safeguard (backed by empirical benchmark in results/open_source_llm_benchmark.json):
    - Detection verdicts and MITRE ATT&CK technique IDs come from the ML detector + STIX enricher.
    - The local LLM (e.g., Cisco Foundation-Sec-8B-Instruct, Qwen2.5-3B-Instruct, or llama.cpp GGUF)
      acts strictly as a grounded SOC analyst narrator explaining the already-verified alert and
      recommended containment steps — preventing small-LLM verdict hallucination.
    - Falls back cleanly to zero-latency deterministic triage if no local LLM server is running.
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
        # 2) Fallback to local llama.cpp OpenAI-compatible server (e.g. llama-server.exe)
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

    def _build_grounded_prompt(self, alert: dict) -> str:
        grounded = {
            "severity": alert.get("severity"),
            "risk_score": alert.get("risk_score"),
            "ensemble_score": alert.get("ensemble_score"),
            "host": alert.get("host"),
            "source_ip": alert.get("source_ip"),
            "process": alert.get("process_name"),
            "syscall": alert.get("event_name"),
            "return_value": alert.get("return_value"),
            "mitre_id": alert.get("primary_technique"),
            "mitre_name": alert.get("primary_technique_name"),
            "tactic": alert.get("primary_tactic"),
            "ioc_hit": alert.get("ioc_hit"),
        }
        return (
            "You are a Tier-2 SOC Analyst. The detection engine has ALREADY verified this alert. "
            "Do NOT contradict the severity or MITRE technique ID. Write a 2-sentence executive summary "
            "explaining attacker intent and the top containment priority.\n"
            f"Verified Alert: {json.dumps(grounded)}"
        )

    def triage(self, alert: dict, allow_network: bool = True) -> dict:
        """Generate a concise incident triage explanation & recommended action."""
        if allow_network:
            backend = self.detect_backend()
            prompt = self._build_grounded_prompt(alert)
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
                            return {"engine": f"ollama:{self.model}", "summary": text, "used_llm": True}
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
                            "max_tokens": 120,
                        },
                        timeout=self.timeout,
                        proxies={"http": None, "https": None},
                    )
                    if res.status_code == 200:
                        text = res.json()["choices"][0]["message"]["content"].strip()
                        if text:
                            return {"engine": f"llama.cpp:{self.model}", "summary": text, "used_llm": True}
                except Exception:
                    pass

        # Deterministic offline fallback (zero latency, reproducible)
        tid = alert.get("primary_technique", "UNKNOWN")
        tname = alert.get("primary_technique_name", "Unmapped Activity")
        tactic = alert.get("primary_tactic", "Unknown")
        host = alert.get("host", "unknown")
        proc = alert.get("process_name", "unknown")
        ret_val = alert.get("return_value", 0)
        ioc = " + STIX/MISP IOC match" if alert.get("ioc_hit") else ""
        err_note = f" (syscall returned errno {ret_val})" if isinstance(ret_val, int) and ret_val < 0 else ""

        action = (
            "Isolate host and escalate for human-approved process termination."
            if alert.get("severity") == "CRITICAL"
            else "Block source IP temporarily and create incident ticket for review."
            if alert.get("severity") == "HIGH"
            else "Monitor host telemetry and correlate follow-up syscalls."
        )
        return {
            "engine": "deterministic-fallback",
            "summary": (
                f"[{alert.get('severity', 'LOW')}] Detected {tactic} / {tid} ({tname}) "
                f"from process '{proc}' on {host}{err_note}{ioc} "
                f"(ensemble={alert.get('ensemble_score', 0):.2f}, risk={alert.get('risk_score', 0):.1f}/100). "
                f"Recommended: {action}"
            ),
            "used_llm": False,
        }
