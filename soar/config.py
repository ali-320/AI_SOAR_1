import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SOAR_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("SOAR_DATA_DIR", str(SOAR_DIR / "runtime")))
PLAYBOOKS_DIR = SOAR_DIR / "playbooks"

# SQLite storage (works completely locally without Docker or external DBs)
DB_PATH = Path(os.getenv("SOAR_DB_PATH", str(DATA_DIR / "ai_soar.db")))

# Optional Elasticsearch integration (nai_stix)
ELASTICSEARCH_URL = os.getenv("ELASTICSEARCH_URL", "http://localhost:9200")
ES_ENABLED = os.getenv("SOAR_ES_ENABLED", "false").lower() in {"1", "true", "yes"}

# Optional local open-source LLM via Ollama (http://localhost:11434)
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
# Recommended local models for 16 GB RAM CPU/GPU laptops:
#   - qwen2.5:3b (fast, ~2 GB RAM)
#   - llama3.2:3b (fast, ~2 GB RAM)
#   - foundation-sec-8b (specialized Cisco security LLM, Q4_K_M ~5 GB RAM)
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "foundation-sec-8b")
OLLAMA_TIMEOUT_SEC = float(os.getenv("OLLAMA_TIMEOUT_SEC", "15"))

# Safety & Governance Controls
DRY_RUN = os.getenv("SOAR_DRY_RUN", "true").lower() in {"1", "true", "yes"}
DEFAULT_COOLDOWN_SEC = int(os.getenv("SOAR_COOLDOWN_SEC", "120"))

# Safeguard allowlists: automated actions can NEVER touch these
PROTECTED_IPS = frozenset({
    "127.0.0.1",
    "::1",
    "0.0.0.0",
    "localhost",
    "10.0.0.1",
    "192.168.1.1",
    "unknown",
})
PROTECTED_PIDS = frozenset({0, 1, 2})
PROTECTED_PROCESSES = frozenset({"systemd", "init", "sshd", "kthreadd", "kernel"})

# Risk severity thresholds (0-100 scale)
SEVERITY_THRESHOLDS = {
    "CRITICAL": 85,
    "HIGH": 65,
    "MEDIUM": 40,
    "LOW": 0,
}

# STIX / Threat Intel local files
STIX_BUNDLE_PATHS = [
    BASE_DIR / "nai_stix" / "stix_data" / "misp_stix_bundle.json",
    BASE_DIR / "nai_stix" / "misp_stix_bundle.json",
]

# Persisted ML/DL model locations
DL_MODELS_DIR = BASE_DIR / "Preprocessing" / "DL_Models"
TFIDF_ARTIFACTS_DIR = BASE_DIR / "Preprocessing" / "Vectorized_tfidf" / "artifacts"
LOCAL_MODEL_PATH = DATA_DIR / "local_hybrid_detector.npz"
