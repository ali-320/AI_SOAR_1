---
title: "AI-SOAR Project Guide"
aliases:
  - AI-SOAR Overview
  - Project Handbook
tags:
  - project/ai-soar
  - guide
  - cybersecurity
created: 2026-12-27
status: active
---

# AI-SOAR — Full Project Guide

> [!abstract] In one sentence
> AI-SOAR is a local-first Security Orchestration, Automation and Response platform. It takes Linux audit events, detects attacks with a hybrid ML model, maps them to MITRE ATT&CK, scores risk from 0 to 100, writes a triage summary, runs safe YAML response playbooks with human approval for destructive steps, records every decision in a tamper-evident audit chain, and shows all of it in an interactive web dashboard with a 3D system map.

> [!info] Related notes
> - [[ORCHESTRATION_BLUEPRINT]] — live architecture blueprint and layer-by-layer plan
> - [[DEMO_AND_PRESENTATION_GUIDE]] — 5-minute demo script and 10-slide outline
> - `README.md` (repo root) — quick start and setup options

---

## 1. Why this project exists

Security Operations Centers (SOCs) face two common problems:

1. **Alert fatigue** — one attacker can generate hundreds of syscall alerts in seconds.
2. **Slow, disconnected tooling** — detection, threat intel, response and reporting live in separate tools, and many prototypes stop at detection.

AI-SOAR closes the whole loop:

**Detect → Enrich → Score → Triage → Respond → Audit → Visualize**

> [!tip] Core design choices
> - **Local-first:** runs on Python + Flask + SQLite + NumPy + YAML. No Docker, no GPU, no paid API key is needed.
> - **Two-tier AI:** the ML detector + threat intel give the verified verdict and MITRE ID. A local LLM only writes the human-readable summary. Small LLMs are not trusted to make verdicts (see [[#7. Evaluation results]]).
> - **Safe by default:** all response actions start in `DRY_RUN` mode. The system logs the exact command that *would* run, without touching the host.

---

## 2. Key facts

| Item | Value |
| :--- | :--- |
| Main language | Python 3.11 – 3.13 |
| Backend | Flask REST API (`soar/app.py`) |
| Database | SQLite (`soar/runtime/ai_soar.db`) |
| Detector | Pure-NumPy hybrid model (`local-hybrid-numpy`, 18 features) |
| Threat intel | MITRE ATT&CK rules + local STIX/MISP bundle |
| Triage narrator | Optional Ollama or llama.cpp + deterministic offline fallback |
| Response | YAML playbooks, cooldowns, allowlists, human-in-the-loop (HITL) queue |
| Audit | Append-only SHA-256 hash chain in SQLite |
| Dashboard | Next.js 14 + React Three Fiber 3D + Recharts + Tailwind (`ui/`), exported to `ui/out` and served by Flask |
| Default URL | `http://127.0.0.1:5000` |
| Automated tests | `tests/test_ai_soar.py` (8 tests) |

---

## 3. System architecture

### 3.1 High-level map

```mermaid
flowchart TB
    subgraph Inputs["Inputs"]
        LOGS["Audit events<br/>JSON from API or CSV sample"]
        SIM["Dashboard simulation<br/>4 built-in scenarios"]
        IOC["STIX / MISP bundle<br/>known bad IPs"]
    end

    subgraph Core["AI-SOAR core (soar/)"]
        PIPE["pipeline.py<br/>orchestrates one event"]
        DET["detector.py<br/>hybrid ML score"]
        ENR["enricher.py<br/>MITRE + IOC lookup"]
        RISK["risk.py<br/>0-100 risk score"]
        LLM["llm_triage.py<br/>summary narrator"]
        PB["playbook_engine.py<br/>match + HITL queue"]
        CONN["connectors.py<br/>safe response actions"]
        AUDIT["audit.py<br/>SHA-256 hash chain"]
    end

    DB[("SQLite<br/>ai_soar.db")]
    UI["Dashboard<br/>Next.js + 3D map"]
    FLASK["Flask app.py<br/>REST API + static UI"]

    LOGS --> PIPE
    SIM --> PIPE
    PIPE --> DET --> ENR --> RISK --> LLM --> PB --> CONN
    IOC --> ENR
    CONN --> DB
    PB --> DB
    PIPE --> DB
    PIPE --> AUDIT
    PB --> AUDIT
    CONN --> AUDIT
    DB --> FLASK --> UI
```

### 3.2 Main folders

| Folder | What it does |
| :--- | :--- |
| `soar/` | Runtime engine: API, pipeline, detector, enricher, risk, LLM triage, playbooks, connectors, audit, scenarios, 3D view data |
| `soar/playbooks/` | Three YAML response playbooks (`PB-001`, `PB-002`, `PB-003`) |
| `ui/` | Next.js dashboard source; built files go to `ui/out` |
| `Preprocessing/` | Older research helpers and data files; not part of the live pipeline |
| `nai_stix/` | Local STIX/MISP bundle for IOC matching |
| `scripts/` | Helper scripts for sample data and CSV replay |
| `results/` | Committed benchmark reports, CSVs and PNG charts |
| `tests/` | Pytest suite for pipeline, safeguards, audit tamper detection and API |

---

## 4. The runtime pipeline, step by step

Every event goes through `AISOARPipeline.process_event()` in `soar/pipeline.py`.

```mermaid
sequenceDiagram
    autonumber
    participant Src as Event source
    participant API as Flask API
    participant Pipe as AISOARPipeline
    participant Det as Hybrid detector
    participant Enr as Enricher
    participant Risk as Risk scorer
    participant Triage as LLM triage
    participant PB as Playbook engine
    participant Conn as Connectors
    participant DB as SQLite
    participant Audit as Audit log

    Src->>API: POST /api/v1/events
    API->>Pipe: process_event(event)
    Pipe->>Det: score_event_live(event)
    Det-->>Pipe: anomaly, MLP, sequence score, ensemble
    Pipe->>Enr: enrich(event)
    Enr-->>Pipe: MITRE techniques + IOC matches
    Pipe->>Risk: compute_risk_score(...)
    Risk-->>Pipe: risk score 0-100 + severity
    alt Low risk and no IOC and not malicious
        Pipe->>Pipe: record event only, no alert
    else Alert
        Pipe->>Triage: triage(alert)
        Triage-->>Pipe: summary + structured triage fields
        Pipe->>PB: run_for_alert(alert)
        PB->>Conn: execute safe steps
        PB->>DB: save run and pending approvals
        Pipe->>DB: save alert and counters
        Pipe->>Audit: append ALERT_CREATED
    end
    Pipe-->>API: result
```

### 4.1 Event input format

Events use a standardized audit-event shape. An event has a top-level `source_ip` and `timestamp`, and a `details` object:

| Field | Meaning |
| :--- | :--- |
| `hostName` | Monitored host name |
| `processName`, `processId`, `parentProcessId` | Process context |
| `userId` | Linux user ID (`0` = root) |
| `eventName` | Syscall or audit event, e.g. `setuid`, `openat`, `execve`, `connect`, `unlinkat` |
| `returnValue` | Syscall return value. Negative values are Linux error codes, e.g. `-13` = permission denied |
| `mountNamespace` | Container or namespace context |
| `stackDepth`, `argsNum`, `args` | Call context and syscall arguments (paths, IPs, ports) |

CSV rows can be converted to this shape with the loader in `Preprocessing/preprocessor.py`.

### 4.2 Stage 1 — Hybrid detection (`soar/detector.py`)

The live detector is pure NumPy. It extracts **18 domain features** from each event:

| Group | Features |
| :--- | :--- |
| Return value | `is_error_return`, `return_signed_log` (keeps the sign of negative errno) |
| Privilege | `is_root_uid`, `is_system_uid`, `is_non_default_mnt_ns` |
| Process | `is_low_pid`, `pid_parent_gap_log`, `stack_depth`, `args_num` |
| Content | `has_sensitive_arg`, `is_high_risk_event`, `is_execve`, `is_privesc`, `is_cred_file_access`, `is_log_deletion`, `is_network_syscall`, `is_perm_change` |
| Time | `log_delta_t` (time since last event on the same host) |

It combines two scores and a short history:

1. **Benign anomaly score** — z-score distance from benign training behaviour. This catches out-of-distribution attacks even when training has few attack rows.
2. **Weighted 2-layer MLP** — trained with NumPy Adam and class weights for rare attack labels.
3. **Sequence context** — keeps the last 10 scores per host in a ring buffer; final score is `max(base, 0.70 * base + 0.30 * rolling_mean)`.

The final `ensemble` score is compared with a tuned threshold. A saved model lives at `soar/runtime/local_hybrid_detector.npz`. If no model exists, the detector falls back to a simple heuristic so the app still runs.

### 4.3 Stage 2 — Threat intel enrichment (`soar/enricher.py`)

**MITRE ATT&CK mapping** uses syscall rules plus keyword context:

| Syscall(s) | Context keyword | Technique | Tactic |
| :--- | :--- | :--- | :--- |
| `setuid`, `setgid`, `setreuid`, `cap_capable` | — | **T1548** Abuse Elevation Control | Privilege Escalation |
| `execve`, `security_bprm_check` | `bash`, `sh`, `python`, `curl`, `wget`, `chmod` | **T1059** Command & Scripting Interpreter | Execution |
| `open`, `openat`, `access` | `/etc/shadow`, `/etc/passwd`, `id_rsa`, `/etc/sudoers` | **T1552** Unsecured Credentials | Credential Access |
| `unlink`, `unlinkat` | `/var/log`, `auth.log`, `bash_history`, `wtmp` | **T1070.004** Indicator Removal | Defense Evasion |
| `connect`, `socket`, `bind`, `listen`, `accept` | — | **T1071** Application Layer Protocol | Command and Control |
| `chmod`, `fchmod`, `fchownat` | `/tmp/`, `/dev/shm`, `cron` | **T1222** File Permission Modification | Persistence |
| `mount`, `umount`, `memfd_create` | — | **T1620** Reflective Code Loading | Defense Evasion |
| `kill`, `prctl` | — | **T1562** Impair Defenses | Defense Evasion |

**IOC lookup** reads indicator patterns from the local STIX/MISP bundles (`nai_stix/misp_stix_bundle.json`, `nai_stix/stix_data/misp_stix_bundle.json`) and matches IPs, domains and file hashes against the event source IP, process name and arguments. The sample bundle contains the test C2 IP `185.100.87.84`.

### 4.4 Stage 3 — Risk score (`soar/risk.py`)

The score is transparent and capped at 100:

$$
\text{Risk} = \min\Big(100,\; 60 \cdot P_{\text{ensemble}} + 20 \cdot I_{\text{IOC}} + 7 \cdot I_{\text{priv}} + 3 \cdot I_{\text{errno}<0} + \min(10,\; 2.5 \cdot (\text{repeat}-1))\Big)
$$

| Score | Severity | Typical handling |
| :---: | :--- | :--- |
| 85 – 100 | `CRITICAL` | High-priority playbook steps, destructive steps go to HITL |
| 65 – 84 | `HIGH` | Playbook response with containment |
| 40 – 64 | `MEDIUM` | Alert, ticket, enrichment |
| 0 – 39 | `LOW` | No alert unless ML flags it or an IOC matches |

An event becomes an alert when the detector says malicious, an IOC matches, or risk is `MEDIUM` or higher.

### 4.5 Stage 4 — Local LLM triage (`soar/llm_triage.py`)

The triage layer builds a **structured triage record** first from verified data. It then adds a short analyst summary. The summary tries, in order:

1. **Ollama** at `http://localhost:11434` (model from `OLLAMA_MODEL`, default `foundation-sec-8b`)
2. **llama.cpp** OpenAI-compatible server at `http://127.0.0.1:18088`
3. **Deterministic offline fallback** — a template summary built from verdict, alert time, severity, technique, user, process, error code and IOC hits.

The structured fields are the same with or without an LLM:

| Field | Meaning |
| :--- | :--- |
| `verdict` | `TRUE_POSITIVE` (ML flags malicious or an IOC matches), `UNCLEAR` (risk is MEDIUM or higher without an ML/IOC hit), or `FALSE_POSITIVE` (none of these) |
| `severity` | `LOW`, `MEDIUM`, `HIGH` or `CRITICAL` from the risk score |
| `what_happened` | Alert ID, UTC fire time, syscall, process, PID, user ID, host, return code, IOC count, ATT&CK mapping, risk and ensemble score |
| `affected` | Host, user ID, process, PID and source IP |
| `evidence` | Syscall, return value, syscall args, IOC matches, file hashes, model scores, risk score and risk factors |
| `attack` | Tactic, technique ID, technique name and the full technique list |
| `next_steps` | Ordered actions based on verdict and severity (for example: close as false positive, monitor host, block IP and open a ticket, or isolate host and escalate) |
| `recommended_action` | First item of `next_steps` |
| `alert_time` | ISO-8601 UTC time of the alert |

The LLM is **grounded**: the prompt gives the already-verified verdict, severity, MITRE ID, risk score, alert time, host, user ID, process, PID, source IP, syscall, return value, args, IOC matches and next steps, and forbids changing them. The response is only a 3-sentence narration of what happened, what is affected and the top priority. If no LLM is available, the same record is returned with the deterministic summary.

The fields are stored in the `alerts` table (`triage_verdict`, `triage_next_steps`, `triage_json`) and inside `raw_json`. Older databases get the new columns through an automatic `ALTER TABLE` migration on startup.

### 4.6 Stage 5 — Playbooks and human approval (`soar/playbook_engine.py`)

Playbooks are declarative YAML files in `soar/playbooks/`:

| ID | Name | Min severity | Matches | Steps |
| :--- | :--- | :--- | :--- | :--- |
| `PB-001` | Privilege Escalation & Command Execution Response | HIGH | `T1548`, `T1059` | enrich host → ticket → block IP (60 min) → **terminate process [HITL]** → notify |
| `PB-002` | Credential Access & Log Tampering Response | HIGH | `T1552`, `T1003`, `T1070.004` | enrich host → ticket → block IP (120 min) → **isolate host [HITL]** → notify |
| `PB-003` | C2 & Threat-Intel IOC Containment | MEDIUM | `T1071` (and IOC hits) | enrich host → ticket → block IP (180 min) → notify |

How the engine works:

- **Matching:** severity must meet `min_severity`, and at least one technique must overlap. If an alert has an IOC hit, `PB-003` is preferred.
- **Cooldown dedup:** key is `(playbook_id, host, source_ip, technique)`. Repeat alerts inside the cooldown (120 s) become `SUPPRESSED` instead of creating duplicate actions. This gives the alert compression ratio.
- **HITL:** any step with `require_approval: true` is not executed. The engine stores a pending approval (`APR-...`) and marks the run `AWAITING_APPROVAL`. An analyst approves or rejects it from the dashboard or API. The decision is then logged and the action runs (or the run becomes `REJECTED`).

```mermaid
stateDiagram-v2
    [*] --> Matched
    Matched --> Suppressed: cooldown active
    Matched --> Executing: cooldown free
    Executing --> Resolved: all steps succeeded
    Executing --> AwaitingApproval: step requires approval
    Executing --> Failed: step failed
    AwaitingApproval --> Executing: analyst approves
    AwaitingApproval --> Resolved: approved action succeeded
    AwaitingApproval --> Rejected: analyst rejects
    AwaitingApproval --> Failed: approved action failed
    Suppressed --> [*]
    Resolved --> [*]
    Rejected --> [*]
    Failed --> [*]
```

### 4.7 Stage 6 — Safe response connectors (`soar/connectors.py`)

Actions: `enrich_host_context`, `create_incident_ticket`, `block_source_ip`, `terminate_process`, `isolate_host`, `notify_webhook`.

| Safeguard | Rule |
| :--- | :--- |
| Dry-run default | `SOAR_DRY_RUN=true`. Actions are recorded in DB and the exact command is logged (e.g. `iptables -A INPUT -s <ip> -j DROP`, `ssh <host> 'kill -9 <pid>'`), but the host is not changed |
| IP allowlist | Never blocks `127.0.0.1`, `::1`, `0.0.0.0`, `localhost`, `10.0.0.1`, `192.168.1.1`, `unknown` |
| PID/process allowlist | Never terminates PID `0`, `1`, `2`, or processes `systemd`, `init`, `sshd`, `kthreadd`, `kernel` |
| Idempotency | Blocking an already blocked IP or isolating an already isolated host returns `already_applied` |
| HITL | `terminate_process` and `isolate_host` are queued for approval in the playbooks |

### 4.8 Stage 7 — Tamper-evident audit (`soar/audit.py`)

Every alert, playbook step, approval decision, suppression and reset is appended to `audit_log`:

```text
record_hash = sha256(ts | actor | event_type | entity_id | payload_json | prev_hash)
```

- The first record chains from `GENESIS_HASH = "0" * 64`.
- Each record stores its `prev_hash` and its own `record_hash`.
- `verify_integrity()` walks the whole chain. Any edited or deleted row breaks the chain and is reported with `broken_at_id` and a reason.
- `POST /api/v1/reset` clears operational tables but **keeps** the audit chain. It appends a `DEMO_STATE_RESET` record.

---

## 5. Data storage

SQLite file: `soar/runtime/ai_soar.db` (override with `SOAR_DB_PATH`). Tables are created on startup.

```mermaid
erDiagram
    ALERTS {
        text alert_id PK
        real ts
        text host
        text source_ip
        text event_name
        text process_name
        int pid
        int user_id
        int return_value
        real ensemble_score
        text severity
        real risk_score
        text primary_technique
        text primary_technique_name
        text primary_tactic
        int ioc_hit
        text playbook_id
        text playbook_state
        text triage_engine
        text triage_summary
        text triage_verdict
        text triage_next_steps
        text triage_json
        real detect_ms
        real respond_ms
        text raw_json
    }
    METRICS_COUNTERS {
        text key PK
        real val
    }
    PLAYBOOK_RUNS {
        text run_id PK
        text alert_id
        text playbook_id
        text state
        text steps_json
        real started_at
        real finished_at
    }
    APPROVALS {
        text approval_id PK
        text run_id
        text alert_id
        text playbook_id
        text action
        text params_json
        text alert_snapshot_json
        text status
        text decided_by
        text decision_note
        real created_at
        real decided_at
    }
    BLOCKED_IPS {
        text ip PK
        text reason
        text alert_id
        real blocked_at
        real expires_at
        text mode
    }
    ISOLATED_HOSTS {
        text host PK
        text reason
        text alert_id
        real isolated_at
        text mode
    }
    TICKETS {
        text ticket_id PK
        text alert_id
        text severity
        text summary
        text status
        real created_at
    }
    TERMINATED_PIDS {
        int id PK
        text host
        int pid
        text process_name
        text alert_id
        real terminated_at
        text mode
    }
    AUDIT_LOG {
        int id PK
        real ts
        text actor
        text event_type
        text entity_id
        text payload_json
        text prev_hash
        text record_hash
    }
```

Events that are **not** alerts are kept only in an in-memory list (`_event_log`, max 500) for the dashboard and 3D view. After a restart the system view is rebuilt from saved alerts.

---

## 6. Detector model (live)

The live detector is the NumPy hybrid model in `soar/detector.py`. It loads `soar/runtime/local_hybrid_detector.npz` at startup. The model stores feature means and standard deviations, the benign baseline, ensemble weights, the threshold and the MLP weights.

```mermaid
flowchart LR
    EV["Audit event"] --> FEAT["18 numeric features"]
    FEAT --> ANOM["Benign anomaly score"]
    FEAT --> MLP["Weighted 2-layer MLP"]
    ANOM --> ENS["Ensemble score"]
    MLP --> ENS
    ENS --> HIST["Per-host sequence buffer<br/>last 10 scores"]
    HIST --> OUT["is_malicious + score"]
```

- If the model file is missing, the detector uses a small heuristic so the app still runs.
- Training uses the same 18 features and needs both benign and attack rows for the supervised part.
- The sequence buffer gives each host a short memory, so a burst of related syscalls raises the score.

---

## 7. Evaluation results (`results/`)

Saved benchmark files: `evaluation_report.json`, `evaluation_summary.md`, `model_comparison.csv`, `soar_operational_metrics.csv`, and three PNG charts in `results/charts/`. The Model Benchmarks tab reads these files.

> [!warning] Honest note on the sample
> These numbers come from a small saved sample split, not from live production traffic. Use them to compare the pipeline stages and to check for regressions.

### 7.1 Detector scores on the sample split

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive majority baseline | 0.1217 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.8787 | 0.0000 |
| Benign anomaly detector | 0.9833 | 0.9814 | 1.0000 | 0.9906 | 0.9384 | 0.9816 | 0.1370 |
| Weighted MLP classifier | 0.9833 | 0.9814 | 1.0000 | 0.9906 | 1.0000 | 1.0000 | 0.1370 |
| Improved hybrid ensemble | 0.9833 | 0.9814 | 1.0000 | 0.9906 | 1.0000 | 1.0000 | 0.1370 |

### 7.2 SOAR operational metrics (600 sample events through the full pipeline)

| KPI | Value |
| :--- | :---: |
| Alerts raised / suppressed by cooldown | 549 / 447 |
| Alert compression ratio | **5.88×** |
| Attack detection rate | **100%** |
| Containment rate (resolved + HITL + suppressed) | **85.01%** |
| Clean benign false positive rate | 19.05% |
| MTTD / MTTR (mean) | 7.805 ms / 7.484 ms |
| Blocked IPs / tickets / pending approvals | 2 / 10 / 6 |
| Audit chain integrity | valid, 1042 records |

### 7.3 Local LLM benchmark (`results/open_source_llm_benchmark.json`)

| Model | Runtime | Load | Avg latency | Valid JSON | Verdict accuracy | MITRE accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` | llama.cpp CPU | 2.67 s | 4.31 s/alert | 5/5 | **1/5** | **1/5** |

**Takeaway:** a sub-1B LLM writes valid JSON but gives wrong verdicts and wrong MITRE IDs, and is much slower than the detector. That is why AI-SOAR uses the ML detector and MITRE/IOC rules for detection and mapping, and only uses LLMs (`Foundation-Sec-8B`, `Qwen2.5-3B`, etc.) as grounded narrators.

---

## 8. Dashboard and 3D system map (`ui/`)

Stack: Next.js 14 (static export), React Three Fiber + Three.js, Recharts, Tailwind CSS, zustand, next-themes. Build with `npm run build`; output goes to `ui/out`, which Flask serves at `/`. If `ui/out` is missing, Flask falls back to a built-in single-page dashboard string.

### 8.1 Dashboard layout

| Area | Content |
| :--- | :--- |
| Header | Status: detector engine, LLM backend, playbook count, IOC count, audit chain badge, mode badge (`DRY_RUN` / `ENFORCE`), light/dark toggle |
| Tabs | **Command Center**, **Approvals**, **Response & Playbooks**, **Model Benchmarks**, **Audit Ledger** |
| Live simulation | Pick a scenario, start/stop, progress bar and step label. Each step is posted to `/api/v1/events` at its scenario offset, so cards, charts, 3D map and table fill over time |
| KPI cards | Events processed, alerts, suppressed, blocked IPs, pending approvals, tickets, MTTD, MTTR |
| Chart cards | Interactive Recharts charts with a summary box that follows the mouse |
| 3D System Map | Full screen button, grid and label toggles, reset view, hover summary, click to zoom and open drill-down panel |
| Recent table | Filterable table of analyzed events with expandable details. Alert details show the structured triage: verdict, severity, time, what happened, affected items, evidence, ATT&CK mapping and next steps |
| Other tabs | Approval queue with approve/reject, playbooks and active containment state, model benchmark table and charts, audit list with chain verify button |

The page fetches data on load and every 5 seconds.

### 8.2 3D system map

Data comes from `GET /api/v1/system` (`soar/system_view.py`), which aggregates recent events into:

- **System core** — hostname, OS, CPU/memory/disk/uptime from `psutil`, counts.
- **AI-SOAR agent** — verdict, analyzed events, harmful count, detector, LLM backend, mode, playbooks, IOCs.
- **Categories** — Network Requests, Local Applications, File Activity.
- **Applications** — processes seen, their syscalls, files, external IPs, alerts and status (`harmless` or `alert`).
- **External IPs** — non-private addresses, direction (inbound/outbound), ports, IOC flag, and which app connects to them.
- **Files** — paths touched, apps, operations, max risk.
- **Links** — app → system ("how the app uses the system"), app → external IP, AI-SOAR → category scan, file → category.

UI behavior:

- Colors: green = clean, red = harmful, violet = AI-SOAR scan, gray = external IP.
- Hover any node or line: a summary card appears near the mouse (system usage, app syscalls, line meaning, IP connection, etc.).
- Click a node or line: the camera zooms in, and `DrillPanel` opens on the right with charts, recent events and details for that item. A "Back"/"Reset view" returns to the full map.
- **Full screen:** uses the browser Fullscreen API on the map container; if that fails, it uses a fixed full-screen overlay. `Esc` exits the overlay, and the page scroll is locked while active.

### 8.3 Simulation scenarios (`soar/scenarios.py`)

| ID | Name | Steps | What happens |
| :--- | :--- | :---: | :--- |
| `priv_esc` | Privilege Escalation | 8 | Benign daemons, then bash `setuid` root, `cap_capable`, `openat /etc/shadow`, `wget` payload from C2 IP, `chmod`, log deletion |
| `credential_access` | Credential Access | 6 | Reads `/etc/shadow` and `id_rsa`, tampers with logs and permissions |
| `c2_network` | C2 Network Connection | 5 | `curl` and `python3` connect to IOC IP `185.100.87.84:4444`, `wget` download |
| `benign_baseline` | Benign Baseline Traffic | 7 | Normal daemon and web activity; detector should flag nothing |

Each scenario is just a timed list of standardized audit events. The UI posts one event per step using the real API, so the backend state is real, not mocked.

---

## 9. REST API reference

| Method | Route | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` and `/<path>` | Serve the built Next.js dashboard (`ui/out`) |
| `GET` | `/api/v1/health` | Health check and dry-run flag |
| `GET` | `/api/v1/metrics` | KPI counters, severity and MITRE breakdown, audit integrity, engine status |
| `GET` | `/api/v1/alerts?limit=` | Recent alerts |
| `POST` | `/api/v1/events` | Ingest one standardized audit event and run the full pipeline |
| `POST` | `/api/v1/simulate` | Run the default 3-event burst, or a named scenario if JSON body has `scenario` |
| `POST` | `/api/v1/replay?limit=` | Replay rows from the local CSV sample |
| `POST` | `/api/v1/reset` | Clear runtime tables and counters; keeps audit chain |
| `GET` | `/api/v1/system` | Aggregated system view for the 3D map and drill panels |
| `GET` | `/api/v1/scenarios` | Scenario definitions and steps |
| `GET` | `/api/v1/playbooks` | Loaded playbook YAML definitions |
| `GET` | `/api/v1/approvals?status=` | Approval queue |
| `POST` | `/api/v1/approvals/<id>/decide` | Approve or reject with `{approve, actor, note}` |
| `GET` | `/api/v1/state` | Blocked IPs, isolated hosts, tickets, terminated PIDs |
| `GET` | `/api/v1/audit?limit=` | Recent audit records |
| `GET` | `/api/v1/audit/verify` | Walk and verify the whole hash chain |
| `GET` | `/api/v1/results` | Saved `evaluation_report.json` |
| `GET` | `/api/v1/llm-benchmark` | Saved local LLM benchmark |
| `GET` | `/results/charts/<file>` | Saved benchmark PNG charts |

---

## 10. Configuration

Environment variables (`soar/config.py` and `soar/llm_triage.py`):

| Variable | Default | Meaning |
| :--- | :--- | :--- |
| `SOAR_HOST` | `127.0.0.1` | Flask bind address |
| `SOAR_PORT` | `5000` | Flask port |
| `SOAR_DB_PATH` | `soar/runtime/ai_soar.db` | SQLite file |
| `SOAR_DATA_DIR` | `soar/runtime` | Runtime data folder |
| `SOAR_DRY_RUN` | `true` | If false, mode shows `ENFORCE` |
| `SOAR_COOLDOWN_SEC` | `120` | Default playbook cooldown |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server |
| `OLLAMA_MODEL` | `foundation-sec-8b` | Ollama model name |
| `OLLAMA_TIMEOUT_SEC` | `15` | LLM request timeout |
| `LLAMA_SERVER_URL` | `http://127.0.0.1:18088` | llama.cpp server fallback |

---

## 11. How to run

### 11.1 Quick start (Linux / macOS / WSL)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-local.txt
chmod +x start_local.sh
./start_local.sh
```

Open `http://127.0.0.1:5000`.

On first run, the script does this automatically:
1. Creates sample audit-event CSVs in `Preprocessing/archive_sample/` if missing.
2. Trains the local hybrid detector and writes `results/` reports if missing.
3. Starts the Flask app.

> [!note] Python version
> Use Python 3.11 – 3.13. `requirements-local.txt` avoids heavy ML frameworks and Docker. `start_local.sh` uses `.venv/bin/python` if it exists.

### 11.2 Common commands

```bash
# Run automated tests
.venv/bin/python -m pytest -q

# Replay CSV events into a running server
.venv/bin/python scripts/replay_demo.py --api-url http://127.0.0.1:5000 --limit 25

# Rebuild the Next.js dashboard after UI changes
cd ui
npx tsc --noEmit
npm run build
```

### 11.3 Optional: local LLM triage

```bash
ollama pull qwen2.5:3b
export OLLAMA_MODEL=qwen2.5:3b
.venv/bin/python -m soar.app
```

If no Ollama or llama.cpp server is running, triage uses the deterministic fallback and the header shows "Deterministic fallback (offline)". The app does not fail.

---

## 12. Security safeguards checklist

- [x] Dry-run mode by default; commands are logged, not executed
- [x] IP allowlist and PID/process allowlist in connectors
- [x] Human-in-the-loop approval queue for destructive steps
- [x] Cooldown deduplication to stop alert storms and duplicate rules
- [x] Idempotent actions (`already_applied`)
- [x] Append-only SHA-256 hash-chained audit ledger with live verification
- [x] Reset preserves the audit trail
- [x] LLM is grounded and cannot override the verified verdict or MITRE ID

> [!question] What is *not* implemented yet?
> The blueprint also lists JWT auth / RBAC, pydantic validation, rate limiting, scheduled threat-intel refresh, analyst feedback learning, drift monitoring and real live firewall/EDR execution. The current app is a single-user local tool. Treat it as a working prototype, not a hardened production system.

---

## 13. Limitations and future work

1. **Benchmark data:** results use a small saved sample, not live traffic. Re-run `evaluate_soar.py` on new data to update them.
2. **Live actions:** connectors only simulate responses. Real `iptables`/SSH execution would need careful hardening and permissions.
3. **Threat intel:** the local bundle contains one sample IOC. A real deployment should refresh IOC feeds regularly.
4. **Event log:** non-alert events live in memory only; restart rebuilds the view from saved alerts.
5. **LLM quality:** use a security-tuned or 3B+ model; small models produce wrong verdicts.
6. **Auth:** the API and dashboard have no login layer.

Possible next steps: JWT + RBAC, scheduled IOC refresh, analyst feedback table, drift monitoring with a retraining gate, a real firewall connector behind the dry-run switch, and more scenarios.

---

## 14. Quick FAQ

> [!faq]- Why not let an LLM detect attacks directly?
> We measured it. `Qwen2.5-0.5B` took ~4.3 s per alert on CPU and got only 1 of 5 verdicts right. The ML detector scores in milliseconds with high F1. LLMs are useful for concise summaries, not verdicts.

> [!faq]- How does the system prove logs were not edited?
> Each audit row stores the hash of the previous row. Editing one byte changes the row hash, and every later `prev_hash` no longer matches. `GET /api/v1/audit/verify` reports the exact broken row.

> [!faq]- What stops automation from blocking localhost or killing sshd?
> Three layers: dry-run default, hardcoded allowlists in `soar/config.py` and `connectors.py`, and mandatory HITL approval for `terminate_process` and `isolate_host`.

> [!faq]- How do I demo it in 5 minutes?
> Follow [[DEMO_AND_PRESENTATION_GUIDE]]. Short version: reset demo → start "Privilege Escalation" scenario → watch cards and 3D map fill → approve one HITL request → show playbooks and blocked IPs → verify audit chain → show model benchmarks.

---

## 15. Glossary

| Term | Meaning |
| :--- | :--- |
| **SOAR** | Security Orchestration, Automation and Response |
| **SOC** | Security Operations Center |
| **Syscall** | Kernel call made by a process, e.g. `openat`, `execve`, `setuid` |
| **MITRE ATT&CK** | Public catalog of attacker tactics and techniques with IDs like `T1548` |
| **STIX / MISP** | Standard formats and feeds for threat indicators (IOCs) |
| **IOC** | Indicator of Compromise, e.g. a known malicious IP |
| **HITL** | Human-in-the-Loop: a person must approve a risky action |
| **MTTD / MTTR** | Mean time to detect / mean time to respond |
| **Dry-run** | Simulate the response and log the command without running it |
| **Ensemble** | Combined score from more than one score or model |
