# AI_SOAR_1 — Local AI-Driven Security Orchestration, Automation & Response

A complete, **local-first, presentation-ready AI-SOAR platform** built with **Python + Flask + SQLite + NumPy + YAML Playbooks** (zero Docker, zero GPU, zero paid API keys required to run!). It automates the full SOC loop:

**Detect (Hybrid ML / DL)** → **Enrich (MITRE ATT&CK + STIX/MISP IOCs)** → **Score Risk (0–100)** → **Triage (Local Ollama LLM or Offline Fallback)** → **Respond (YAML Playbooks + HITL Approvals + Dry-Run Safeguards)** → **Audit (SHA-256 Hash Chain)**

---

## 1. One-Command Quick Start (Share With Teammates)

### Option A — Windows (PowerShell)
```powershell
pip install -r requirements-local.txt
.\start_local.ps1
```

### Option B — Linux / macOS / WSL
```bash
pip install -r requirements-local.txt
chmod +x start_local.sh && ./start_local.sh
```

Then open **`http://127.0.0.1:5000`** in your browser.
Click **Simulate Attack Burst** to trigger live detection, MITRE mapping, risk scoring, automated containment, and HITL approval queuing.

Optional live replay from another terminal:
```powershell
python scripts/replay_demo.py --api-url http://127.0.0.1:5000 --limit 25
```

---

## 2. Saved Results & Metrics (Committed in `results/`)

All benchmark metrics, CSV exports, reports, and charts are saved right inside this repo so teammates can inspect or put them straight into slides/reports:

| File | Description |
| :--- | :--- |
| [results/evaluation_summary.md](results/evaluation_summary.md) | Full Markdown evaluation report comparing naive baseline vs improved models + SOAR KPIs |
| [results/evaluation_report.json](results/evaluation_report.json) | Complete structured JSON report (also served live in the dashboard's **Model Metrics & Charts** tab) |
| [results/model_comparison.csv](results/model_comparison.csv) | Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, FPR, and Confusion Matrix per model |
| [results/soar_operational_metrics.csv](results/soar_operational_metrics.csv) | MTTD, MTTR, Dedup Compression Ratio, Containment Rate, FP Rate, Audit Integrity |
| [results/charts/model_comparison.png](results/charts/model_comparison.png) | Dark-mode bar chart comparing all detection models |
| [results/charts/confusion_matrix_hybrid.png](results/charts/confusion_matrix_hybrid.png) | Hybrid ensemble confusion matrix heatmap |
| [results/charts/soar_operational_summary.png](results/charts/soar_operational_summary.png) | SOAR operational KPI summary chart |

To regenerate everything at any time:
```powershell
python scripts/generate_sample_beth.py
python soar/evaluate_soar.py --data-dir ./Preprocessing/archive_sample --results-dir ./results
```

To run the automated test suite:
```powershell
python -m pytest tests/test_ai_soar.py -v
```

---

## 3. Setup Requirements

### Minimal Local Setup (Recommended for Demos & Teammates)
- **Python 3.11 – 3.13** (`requirements-local.txt`: `numpy`, `pandas`, `flask`, `PyYAML`, `requests`, `tqdm`, `matplotlib`, `pytest`)
- **Hardware:** 4+ CPU cores, **8 GB RAM**, **< 2 GB disk** (no GPU, no Docker)

### Optional: Local Open-Source LLM Triage (Ollama)
- **Recommended (16 GB RAM CPU):** `qwen2.5:3b` or `llama3.2:3b` (~2–2.5 GB RAM)
- **Security-Specialized (16–32 GB RAM):** Cisco **`foundation-sec-8b`** (Q4_K_M GGUF, ~5–6 GB RAM)
```powershell
ollama pull qwen2.5:3b
$env:OLLAMA_MODEL="qwen2.5:3b"
python -m soar.app
```
The system auto-detects Ollama at `http://localhost:11434` and falls back cleanly to deterministic triage when Ollama is not running.

### Optional: Full Deep Learning Pipeline (`Preprocessing/`) on Real Kaggle BETH
- Download CSVs from `https://www.kaggle.com/datasets/katehighnam/beth-dataset` into `Preprocessing/archive/`.
- Use a **Python 3.11 or 3.12 virtualenv** (best TensorFlow wheel compatibility) and install `requirements.txt`.
- Run the upgraded pipeline documented in [Preprocessing/Read_me.txt](Preprocessing/Read_me.txt) (BatchNorm FNN, Dual-Pool 1D-CNN, BiLSTM, benign-only Autoencoder, focal loss, aligned `float32` tensors, persisted `joblib` artifacts).
- Also re-run `python soar/evaluate_soar.py --data-dir ./Preprocessing/archive --results-dir ./results` to save real-world Kaggle BETH metrics!

### Optional: ELK + MITRE STIX (`nai_stix/`)
```powershell
cd nai_stix
docker compose up -d
python fetch_and_send_stix.py
```
Kibana: `http://localhost:5601` (create data view `stix_objects*`).

---

## 4. Security Safeguards Built In

1. **Dry-Run Mode by Default (`SOAR_DRY_RUN=true`)**: Logs exact containment commands (`iptables`, `kill -9`) safely without altering host networking/processes.
2. **Allowlists**: Never blocks `127.0.0.1`, gateway IPs, or `unknown`; never terminates PID `0`, `1`, `2`, `systemd`, `init`, or `sshd`.
3. **Human-in-the-Loop (HITL)**: Destructive actions (`terminate_process`, `isolate_host`) pause in the dashboard approval queue until an analyst clicks Approve/Reject.
4. **Idempotency & Cooldowns**: Prevents duplicate firewall rules and suppresses alert storms via playbook cooldown keys.
5. **Tamper-Evident Audit Ledger**: Every alert, playbook step, approval decision, and reset is appended to a **SHA-256 hash-chained SQLite ledger** with live verification (`/api/v1/audit/verify`).

---

## 5. Project Structure

```text
AI_SOAR_1/
├── start_local.ps1 / start_local.sh   # One-command local startup
├── requirements-local.txt             # Minimal local deps (no TF/Docker)
├── requirements.txt                   # Full ML/DL + ELK deps
├── results/                           # Committed metrics, CSVs, summary & PNG charts
├── soar/                              # Core AI-SOAR engine, playbooks & Flask SOC dashboard
│   ├── app.py                         # REST API + 5-tab dark-mode SOC Command Center
│   ├── pipeline.py                    # End-to-end detect -> enrich -> risk -> triage -> respond
│   ├── detector.py                    # Pure-NumPy Hybrid Detector + per-host ring buffer
│   ├── enricher.py                    # MITRE ATT&CK mapper + STIX/MISP IOC matcher
│   ├── risk.py                        # Transparent 0-100 risk scoring
│   ├── llm_triage.py                  # Optional Ollama local LLM + deterministic fallback
│   ├── playbook_engine.py             # YAML playbook runner, cooldowns & HITL queue
│   ├── connectors.py                  # Dry-run/live response actions + allowlists
│   ├── audit.py                       # SHA-256 hash-chained audit logger
│   ├── evaluate_soar.py               # ML + SOAR benchmark & chart/report generator
│   └── playbooks/                     # PB-001 (PrivEsc), PB-002 (Cred/Logs), PB-003 (C2/IOC)
├── scripts/
│   ├── generate_sample_beth.py        # BETH-schema synthetic generator (mirrors class shift)
│   └── replay_demo.py                 # Live CSV event replayer
├── tests/
│   └── test_ai_soar.py                # Automated pytest suite
├── Preprocessing/                     # Upgraded BETH DL pipeline (FNN/CNN/BiLSTM/Autoencoder)
└── nai_stix/                          # Optional ELK + MITRE ATT&CK STIX 2.1 ingestion
```
