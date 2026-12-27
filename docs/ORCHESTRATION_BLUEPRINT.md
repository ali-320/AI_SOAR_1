# AI-SOAR Orchestration & Automation Blueprint

This note describes the **live architecture** of the AI-SOAR system. It covers the Flask API, the local pipeline, the dashboard, and the 3D system map. Old research files and old training models are not part of this architecture.

> [!info] Related notes
> - [[PROJECT_GUIDE]] — full project guide
> - [[DEMO_AND_PRESENTATION_GUIDE]] — live demo script

---

## 1. End-to-End Architecture

```mermaid
flowchart TB
    subgraph Inputs["1. Inputs"]
        EV["Audit events<br/>JSON from API or scenarios"]
        SIM["Dashboard simulation<br/>4 built-in scenarios"]
        STIX["Local STIX / MISP bundle<br/>known bad IPs, domains, hashes"]
    end

    subgraph Core["2. AI-SOAR core (soar/)"]
        PIPE["pipeline.py<br/>one event at a time"]
        DET["detector.py<br/>NumPy hybrid detector"]
        ENR["enricher.py<br/>MITRE rules + IOC lookup"]
        RISK["risk.py<br/>0-100 risk score"]
        TRIAGE["llm_triage.py<br/>structured triage + summary"]
        PB["playbook_engine.py<br/>match, cooldown, HITL"]
        CONN["connectors.py<br/>safe response actions"]
        AUDIT["audit.py<br/>SHA-256 hash chain"]
    end

    subgraph Storage["3. Storage"]
        DB[("SQLite<br/>soar/runtime/ai_soar.db")]
    end

    subgraph UI["4. Live dashboard"]
        FLASK["Flask app.py<br/>REST API + static UI"]
        NEXT["Next.js dashboard<br/>charts, tables, 3D map"]
    end

    EV --> PIPE
    SIM --> PIPE
    STIX --> ENR
    PIPE --> DET --> ENR --> RISK --> TRIAGE --> PB --> CONN
    PIPE --> DB
    PB --> DB
    CONN --> DB
    PIPE --> AUDIT
    PB --> AUDIT
    CONN --> AUDIT
    DB --> FLASK --> NEXT
```

The system is local-first. It needs only Python, Flask, SQLite, NumPy and the built dashboard. No external service is required.

---

## 2. Runtime Layers

### Layer 1 — Event input

- `POST /api/v1/events` accepts one standardized audit event. It has `timestamp`, `source_ip` and a `details` object with process, user, syscall, return value, mount namespace and args.
- The dashboard posts events step by step from `soar/scenarios.py`.
- `POST /api/v1/simulate` runs a built-in attack burst.
- `POST /api/v1/replay` replays rows from a local CSV sample into the same API.

### Layer 2 — Detection (`soar/detector.py`)

The live detector is pure NumPy. It loads `soar/runtime/local_hybrid_detector.npz` at startup.

- **18 features** per event: return value sign, root/system user, non-default mount namespace, low PID, PID gap, stack depth, args count, sensitive path keyword, high-risk syscall, privilege syscall, credential access, log deletion, network syscall, permission change, and time delta.
- **Benign anomaly score**: z-score distance from benign behaviour.
- **Weighted 2-layer MLP**: class-weighted classifier.
- **Sequence context**: last 10 scores per host in a ring buffer.
- **Ensemble**: combines the base score with the rolling average.
- If no model file exists, the app uses a small heuristic so it still runs.

### Layer 3 — Enrichment (`soar/enricher.py`)

1. **MITRE ATT&CK mapping**: fixed syscall rules with keyword context. For example `setuid` maps to T1548, `openat /etc/shadow` maps to T1552, `connect` maps to T1071.
2. **IOC matching**: the local STIX/MISP bundle supplies known bad IPs, domains and hashes. The enricher checks the event source IP, process name and args. A match sets `ioc_hit` and adds risk.

### Layer 4 — Risk scoring (`soar/risk.py`)

$$
\text{Risk} = \min\Big(100,\; 60 \cdot P_{\text{ensemble}} + 20 \cdot I_{\text{IOC}} + 7 \cdot I_{\text{priv}} + 3 \cdot I_{\text{errno}<0} + \min(10,\; 2.5 \cdot (\text{repeat}-1))\Big)
$$

| Range | Severity | Handling |
| :--- | :--- | :--- |
| 85 – 100 | `CRITICAL` | High-priority playbook, destructive steps go to HITL |
| 65 – 84 | `HIGH` | Playbook response with containment |
| 40 – 64 | `MEDIUM` | Alert, ticket and enrichment |
| 0 – 39 | `LOW` | No alert unless ML flags it or an IOC matches |

### Layer 5 — Triage (`soar/llm_triage.py`)

Triage builds a structured record from verified data:

- `verdict` — `TRUE_POSITIVE`, `UNCLEAR` or `FALSE_POSITIVE`
- `severity`, `alert_time`
- `what_happened`, `affected`, `evidence`
- `attack` (tactic, technique ID, technique name)
- `next_steps`, `recommended_action`

Then it adds a short summary. The summary comes from Ollama, llama.cpp, or a deterministic fallback. The LLM is grounded and cannot change the verdict, severity or MITRE ID.

### Layer 6 — Playbooks and HITL (`soar/playbook_engine.py`)

- Three YAML playbooks: `PB-001` (privilege escalation and execution), `PB-002` (credential access and log tampering), `PB-003` (C2 and IOC containment).
- Matching uses minimum severity and matching techniques.
- Cooldown dedup uses `(playbook_id, host, source_ip, technique)`. Repeat runs become `SUPPRESSED`.
- Destructive steps (`terminate_process`, `isolate_host`) pause in `AWAITING_APPROVAL`. An analyst approves or rejects them in the dashboard or API.

```mermaid
stateDiagram-v2
    [*] --> Matched
    Matched --> Suppressed: cooldown active
    Matched --> Executing: cooldown free
    Executing --> Resolved: all steps succeeded
    Executing --> AwaitingApproval: step needs approval
    AwaitingApproval --> Executing: analyst approves
    AwaitingApproval --> Rejected: analyst rejects
    Executing --> Failed: step error
    Suppressed --> [*]
    Rejected --> [*]
    Resolved --> [*]
    Failed --> [*]
```

### Layer 7 — Safe connectors (`soar/connectors.py`)

- Actions: enrich host context, create ticket, block source IP, terminate process, isolate host, notify webhook.
- `DRY_RUN=true` by default. The app logs the command it would run and does not touch the host.
- Allowlists protect `127.0.0.1`, private or gateway addresses, PID 0/1/2, `systemd` and `sshd`.
- Repeat actions return `already_applied`.

### Layer 8 — Audit (`soar/audit.py`)

Each record stores `prev_hash` and `record_hash = sha256(ts | actor | event_type | entity_id | payload_json | prev_hash)`. `GET /api/v1/audit/verify` walks the chain and reports the first broken row. Reset clears operational tables but keeps the audit chain.

---

## 3. Storage

SQLite file `soar/runtime/ai_soar.db` holds:

- `alerts` (including `triage_verdict`, `triage_next_steps`, `triage_json`, `raw_json`)
- `playbook_runs`, `approvals`
- `blocked_ips`, `isolated_hosts`, `tickets`, `terminated_pids`
- `metrics_counters`
- `audit_log`

Non-alert events stay in memory (`_event_log`, max 500) for the dashboard and 3D map.

---

## 4. Live Dashboard (`ui/`)

Next.js 14 static export served by Flask from `ui/out`.

- **Header**: detector engine, LLM backend, playbook and IOC counts, audit chain badge, `DRY_RUN` badge, light/dark toggle.
- **Tabs**: Command Center, Approvals, Response & Playbooks, Model Benchmarks, Audit Ledger.
- **Command Center**: KPI cards, live simulation with 4 scenarios, chart cards with mouse-following summaries, 3D system map, and a recent-data table (events and alerts) with expandable details.
- **Structured triage in details**: verdict, severity, time, what happened, affected items, evidence, ATT&CK mapping and next steps.
- **3D system map**: nodes for system, AI-SOAR agent, applications, external IPs and files, plus links. Hover shows a summary. Click zooms in and opens a drill panel with charts and events. Full screen is supported.
- **Polling**: the page fetches data every 5 seconds.

```mermaid
flowchart LR
    PIPE["/api/v1/events"] --> DB[("SQLite")]
    DB --> API["Flask API"]
    API --> FE["Next.js dashboard"]
    FE --> POLL["Poll every 5s"]
    FE --> SIM["Scenario runner<br/>posts events step by step"]
    SIM --> PIPE
```

---

## 5. Safeguards

- Dry-run mode by default.
- IP and process allowlists.
- Mandatory HITL approval for destructive actions.
- Cooldown deduplication and idempotent actions.
- Hash-chained audit ledger with live verification.
- Grounded triage: the LLM cannot change verified fields.
- Reset keeps the audit trail.

---

## 6. Current Gaps and Next Steps

- No login layer or role-based access.
- Connectors simulate actions; live firewall or host execution needs hardening.
- The local IOC bundle is small; a real deployment should refresh feeds.
- Non-alert events are memory-only.
- Possible next steps: authentication, analyst feedback, drift monitoring, scheduled IOC refresh, more scenarios.
