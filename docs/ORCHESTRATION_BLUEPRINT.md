# AI-SOAR Orchestration & Automation Blueprint

This document answers Task 2: **how to orchestrate the existing modules (`nai_stix` + BETH DL models) into an automated, production-style AI-SOAR system** suitable for an Information Security project.

---

## 1. End-to-End Architecture

```mermaid
flowchart LR
    subgraph Sources["1. Data Sources"]
        BETH["BETH / Linux Audit Logs"]
        STIX["MITRE ATT&CK STIX 2.1 + MISP IOCs"]
    end

    subgraph Ingest["2. Ingestion & Normalization"]
        API["FastAPI / Flask Ingest API"]
        NORM["preprocessor.py + EventFeaturePipeline"]
    end

    subgraph Detect["3. AI Detection Engine"]
        AE["Autoencoder (OOD Score)"]
        DL["FNN + 1D-CNN + BiLSTM"]
        ENS["Weighted Ensemble + Thresholds"]
    end

    subgraph Enrich["4. Threat Intel Enrichment"]
        MATCH["MITRE Technique Mapper"]
        IOC["IOC Lookup (ES or Local JSON)"]
    end

    subgraph SOAR["5. Orchestration & Response"]
        RISK["Risk Scorer (0-100)"]
        PB["YAML Playbook Engine"]
        HITL["Approval Queue (High-Impact)"]
        ACT["Response Connectors (Dry-Run / Live)"]
    end

    subgraph Vis["6. Persistence & Visibility"]
        DB["SQLite / Elasticsearch"]
        AUDIT["Hash-Chained Audit Log"]
        UI["SOC Dashboard / Kibana"]
    end

    BETH --> API --> NORM
    NORM --> AE --> ENS
    NORM --> DL --> ENS
    ENS -->|score >= threshold| MATCH
    STIX --> IOC --> MATCH
    MATCH --> RISK --> PB
    PB -->|low/medium| ACT
    PB -->|critical/destructive| HITL --> ACT
    ACT --> DB --> UI
    ACT --> AUDIT
    MATCH --> DB
```

### Design Principle: Dual-Mode (ELK-Optional)
Keep **Elasticsearch/Kibana** as an optional backend connector rather than a hard startup dependency:
- **Standalone Mode (default for fast demos & tests)**: SQLite + local MITRE STIX JSON cache + lightweight web dashboard.
- **Enterprise Mode (when Docker/ELK is running)**: Same storage interface indexes alerts and playbook runs into Elasticsearch (`soar_alerts`, `soar_actions`, `stix_objects`) for Kibana visualizations.

---

## 2. How Each Layer Works & Connects to Your Existing Code

### Layer 1: Event Ingestion & Queueing
- **Reuse**: `Preprocessing/preprocessor.py` (`parse_beth_csv_row`) and `Preprocessing/TF-IDF.py` (`EventFeaturePipeline.load`).
- **Add**: An ingestion endpoint (`POST /api/v1/events`) + a **log replayer** (`scripts/replay_beth.py`) that streams historical BETH CSV rows at configurable speed to simulate live endpoint telemetry during demos.
- **Buffering**: Maintain a small **per-host ring buffer** of the last `seq_len=10` transformed feature vectors (`collections.deque(maxlen=10)`) so CNN and BiLSTM can run real-time sequence inference instead of batch files.

### Layer 2: Multi-Model Scoring Service
- **Load once at startup**:
  - `Preprocessing/Vectorized_tfidf/artifacts/` (`tfidf_vectorizer.joblib`, `numerical_scaler.joblib`, `kmeans_profiler.joblib`)
  - `Preprocessing/DL_Models/` (`autoencoder_model.keras`, `fnn_model.keras`, `cnn_model.keras`, `lstm_model.keras`)
  - `Preprocessing/DL_Models/reports/thresholds.json` + `ensemble_report.json` (weights + `autoencoder_meta.json`)
- **Output schema per event**:
  ```json
  {
    "alert_id": "evt-9f2c...",
    "timestamp": 1734812000.42,
    "host": "ip-10-100-1-26",
    "source_ip": "10.100.1.26",
    "event_name": "execve",
    "process_name": "bash",
    "pid": 1420,
    "return_value": -13,
    "scores": {
      "autoencoder": 0.91,
      "fnn": 0.78,
      "cnn": 0.84,
      "lstm": 0.87,
      "ensemble": 0.86
    },
    "is_malicious": true
  }
  ```

### Layer 3: Threat Intelligence Enrichment (`nai_stix`)
Fix `nai_stix/` by removing `stdout { codec => rubydebug }` noise from `logstash.conf` and turning STIX data into an active **lookup index**:
1. **Behavioral → MITRE ATT&CK Mapping**:
   | Syscall / `threat_type` | Context Trigger | MITRE Tactic | Technique ID |
   | :--- | :--- | :--- | :--- |
   | `execve` (`Command Execution`) | `bash`, `sh`, `curl`, `wget`, `python` | Execution | **T1059** (Command & Scripting Interpreter) |
   | `setuid` / `setgid` / `cap_capable` | `returnValue == 0` or `uid == 0` | Privilege Escalation | **T1548** (Abuse Elevation Control) |
   | `open` / `openat` (`File Access`) | `/etc/shadow`, `/etc/passwd`, `id_rsa` | Credential Access | **T1003 / T1552** (OS Credential Dumping / Unsecured Creds) |
   | `unlink` / `unlinkat` (`File Deletion`) | logs, history, `/var/log/` | Defense Evasion | **T1070.004** (Indicator Removal) |
   | `connect` / `socket` (`Network`) | External IP or IOC hit | Command & Control | **T1071** (Application Layer Protocol) |
   | `chmod` / `fchownat` | `+x` on `/tmp/` or `/dev/shm/` | Persistence / Execution | **T1222** (File & Directory Permissions) |
2. **IOC Matching**: Match `source_ip`, destination IPs, domains, or hashes from `misp_stix_bundle.json` (and STIX `indicator` patterns stored in ES `stix_objects`).

### Layer 4: Risk Scoring (Reducing Alert Fatigue)
Combine AI probability, threat intel context, and privilege context into a single transparent **0–100 Risk Score**:

$$\text{Risk} = \min\!\big(100,\; 60 \cdot P_{\text{ensemble}} + 20 \cdot I_{\text{IOC\_hit}} + 10 \cdot I_{\text{root\_or\_priv}} + 10 \cdot I_{\text{repeat\_burst}}\big)$$

| Risk Range | Severity | Default Action Mode |
| :--- | :--- | :--- |
| `0–39` | Info / Low | Log only (no alert) |
| `40–64` | Medium | Enrich + create alert ticket + notify analyst |
| `65–84` | High | Auto-execute reversible containment (e.g., temporary IP block, rate-limit, snapshot process metadata) |
| `85–100` | Critical | Immediate alert + **Human-in-the-Loop approval** (or auto-isolate host if policy enables) |

---

## 3. Declarative Playbook Engine (Orchestration Core)

Instead of hardcoding `if/else` actions in Python, define **YAML playbooks** under `soar/playbooks/`. That makes orchestration transparent, auditable, and easy to extend.

### Example Playbook (`soar/playbooks/priv_esc_response.yml`)
```yaml
name: Privilege Escalation Containment
id: PB-001
enabled: true
mode: enforce   # or "dry_run" for safe demo / testing
match:
  min_severity: HIGH
  mitre_techniques:
    - T1548
    - T1059
cooldown_seconds: 300   # prevents alert storm / duplicate blocking per host+IP

steps:
  - action: enrich_host_context
    description: Fetch recent 10 syscalls & active user sessions for the host.

  - action: create_incident_ticket
    severity: "{{ alert.severity }}"
    summary: "Suspected {{ alert.mitre_name }} on {{ alert.host }} (risk={{ alert.risk_score }})"

  - action: block_source_ip
    require_approval: false
    target: "{{ alert.source_ip }}"
    ttl_minutes: 60

  - action: terminate_process
    require_approval: true   # destructive -> routes to analyst approval queue
    host: "{{ alert.host }}"
    pid: "{{ alert.pid }}"

  - action: notify_webhook
    channel: soc-alerts
    message: "PB-001 executed for {{ alert.alert_id }} on {{ alert.host }}"
```

### Playbook State Machine
```mermaid
stateDiagram-v2
    [*] --> New
    New --> Enriched: MITRE + IOC lookup
    Enriched --> Suppressed: Dedup / Cooldown active
    Enriched --> Executing: Matched Playbook (auto steps)
    Executing --> AwaitingApproval: Step has require_approval=true
    AwaitingApproval --> Executing: Analyst Approves
    AwaitingApproval --> Rejected: Analyst Rejects
    Executing --> Resolved: All steps succeeded
    Executing --> Failed: Step error (logged + retry)
    Suppressed --> [*]
    Rejected --> [*]
    Resolved --> [*]
    Failed --> [*]
```

### Essential Orchestration Safeguards (Critical for InfoSec Grading!)
1. **Dry-Run / Simulation Mode by Default**: Response connectors (`block_ip`, `kill_process`, `isolate_host`) write simulated firewall/EDR commands to a state table and log exact OS commands that *would* run (`iptables -A INPUT -s ... -j DROP`), avoiding accidental lockout during demos.
2. **Idempotency & Cooldowns**: Keyed by `(playbook_id, host, source_ip, technique)` so one noisy attacker generates 1 correlated incident with 50 linked events instead of 50 redundant firewall rules.
3. **Allowlist / Safeguard Rails**: Never block `127.0.0.1`, gateway IPs, or critical system PIDs (`PID 1`, `sshd` parent).
4. **Human-in-the-Loop (HITL)**: Destructive actions (`kill_process`, `isolate_host`) pause cleanly in `AwaitingApproval` state until an authorized `admin`/`analyst` approves via API/UI.
5. **Hash-Chained Audit Log**: Every action stores `prev_hash` + `sha256(record + prev_hash)` in SQLite/JSONL — gives tamper-evident non-repudiation for every AI and analyst decision.
6. **API Security**: JWT authentication, RBAC (`viewer`, `analyst`, `admin`), input validation (`pydantic`), no secrets in code (`.env`), and rate limiting.

---

## 4. Automation Beyond Runtime: MLOps & Continuous Improvement

An automated AI-SOAR should also automate its **own lifecycle**:
1. **Scheduled Threat-Intel Refresh**: Cron / background job pulls updated MITRE ATT&CK STIX bundles + MISP IOCs daily, deduplicates by STIX `id` + `modified`, and hot-reloads the matcher.
2. **Analyst Feedback Loop (Active Learning)**: When an analyst marks an alert **True Positive** or **False Positive** in the dashboard, store that verified event in a feedback table (`feedback_events`).
3. **Drift Monitoring & Retraining Gate**: Track rolling feature drift (error-return rate, prediction score distribution) and false-positive rate. Trigger a retraining job (`preprocessor → TF-IDF → data_prepare → train_* → ensemble`) that promotes new `.keras` models **only if** validation `PR-AUC` / `F1` beats the current production model (`model_registry.json`).
4. **CI Checks**: Run unit tests on preprocessing, feature schema, playbook YAML validation, and safeguard allowlists before deployment.

---

## 5. Proposed Module Layout (Next Implementation Phase)

Keep existing folders intact and add a clean `soar/` package alongside them:

```text
AI_SOAR_1/
├── nai_stix/                   # Existing ELK + STIX ingestion (cleaned up)
├── Preprocessing/              # Upgraded ML pipeline (done in Task 1)
│   ├── preprocessor.py
│   ├── TF-IDF.py
│   ├── event_profiler.py
│   ├── data_prepare.py
│   └── Model_Training/
├── soar/                       # New orchestration & automation layer
│   ├── config.py               # Dual-mode (SQLite / ES), thresholds, dry-run toggle
│   ├── inference.py            # Loads artifacts + per-host ring buffer + ensemble scorer
│   ├── enricher.py             # MITRE ATT&CK STIX + MISP IOC enrichment
│   ├── risk.py                 # Transparent 0-100 risk scoring & severity tiers
│   ├── playbook_engine.py      # YAML parser, cooldown/dedup, HITL state machine
│   ├── connectors.py           # Safe Dry-Run/Live response actions + allowlists
│   ├── audit.py                # Hash-chained tamper-evident audit logger
│   ├── app.py                  # Flask/FastAPI REST API + JWT/RBAC + dashboard UI
│   └── playbooks/              # YAML playbooks (priv_esc, cred_access, c2_beacon)
├── scripts/
│   └── replay_beth.py          # Streams BETH CSV rows into /api/v1/events for live demos
└── requirements.txt
```

## 6. Recommended Build Order (Fastest Path to Complete Demo)

| Milestone | Deliverable | Effort |
| :--- | :--- | :--- |
| **M1 (Done)** | Fixed BETH preprocessing, leak-free feature artifacts, aligned `float32` tensors, upgraded FNN/CNN/BiLSTM + Autoencoder, proper metrics & ensemble | Completed |
| **M2** | Install TF/sklearn in Python 3.11/3.12 venv, download BETH CSVs, run pipeline, record real Precision/Recall/F1/PR-AUC table (compare old `0.16` vs new!) | ~1–2 hours |
| **M3** | Build `soar/` (`enricher.py`, `risk.py`, `playbook_engine.py`, `connectors.py`, `audit.py`) with 3 YAML playbooks + dry-run mode | ~2–3 hours |
| **M4** | Build `soar/app.py` (REST API + dark SOC dashboard) + `scripts/replay_beth.py` so teammates can see live end-to-end detection → MITRE enrichment → playbook execution | ~2–3 hours |
| **M5** | Optional: Connect ELK (`nai_stix`) + JWT/RBAC auth + write final InfoSec report & demo recording | ~1–2 hours |
