# AI-SOAR — Final Presentation Outline & Evaluator Demo Guide

Everything you need to create your final slides and run a smooth **5-minute live demo** locally on your laptop. The demo uses only the live dashboard and local backend. No cloud API, no Docker, and no internet are needed.

> [!info] Related notes
> - [[PROJECT_GUIDE]] — full project guide and API reference
> - [[ORCHESTRATION_BLUEPRINT]] — live architecture blueprint

---

## Part 1 — How to Run the Project Before the Evaluator Arrives (2 Minutes)

### Step 1: Start the local app
```bash
cd /path/to/AI_SOAR_1
./start_local.sh
```
Wait until you see:
```text
[+] AI-SOAR Local SOC Dashboard running on http://127.0.0.1:5000
```

### Step 2 (Optional): Enable Live Local Open-Source LLM Narration
If you want to show a real local LLM running on CPU alongside the dashboard, start an Ollama or llama.cpp server before the app. For example with llama.cpp:
```bash
llama-server -m qwen2.5-0.5b-instruct-q4_k_m.gguf --host 127.0.0.1 --port 18088 -c 1024
```
Use `Foundation-Sec-8B-Instruct` or `Qwen2.5-3B-Instruct` if available. Refresh the dashboard and the header shows the active LLM backend. Without a server, the deterministic fallback still works.

### Step 3: Open the Dashboard in Browser
Go to **`http://127.0.0.1:5000`** and click **Reset demo** once, so the dashboard starts clean (`0` alerts) right before the evaluator sits down.

---

## Part 2 — 5-Minute Live Demo Script for the Evaluator

Follow this sequence in front of the evaluator:

### 1. Explain the Architecture (30 seconds — *Command Center* tab)
- Point to the header status line:
  - `Detector: local-hybrid-numpy` — pure-NumPy hybrid detector with 18 features
  - `Mode: DRY_RUN` — the app logs the exact `iptables` / `kill -9` commands without touching the host
  - `Audit chain OK` — SHA-256 hash-chained SQLite ledger
- Explain the flow: event → detection → MITRE/IOC enrichment → risk score → structured triage → playbook + HITL → audit → dashboard.

### 2. Trigger Live Attack Detection & Automated Response (60 seconds)
- Pick the **Privilege Escalation** scenario and click **Start simulation**.
- The dashboard posts events one by one and fills up live:
  - `setuid` privilege escalation → **MITRE `T1548`** (`PB-001`)
  - `openat /etc/shadow` with return `-13` and IOC `185.100.87.84` → **MITRE `T1552`** (`PB-002`, `CRITICAL`)
  - `connect` to C2 IOC `185.100.87.84:4444` → **MITRE `T1071`** (`PB-003`)
- Show the **KPI cards** updating (`MTTD`, `MTTR`, `Blocked IPs`, `Tickets Created`, `Pending Approvals`), the **Top MITRE ATT&CK Techniques** chart, and the **AI Triage Summary** column.
- Expand one alert row in **Recent Analyzed Data** to show the structured triage: verdict, severity, alert time, what happened, affected host/user/process, evidence, ATT&CK mapping and next steps.

### 3. Show Alert Compression / Dedup (45 seconds)
- Run a scenario twice, or use the API replay with a small CSV sample.
- Point out **`Suppressed (Dedup)`**: cooldown deduplication suppresses repeat bursts instead of creating duplicate firewall rules, while every alert is still logged.

### 4. Demonstrate Human-in-the-Loop (HITL) Governance (45 seconds — *Approvals* tab)
- Switch to **Approvals**.
- Explain: low-risk actions like creating a ticket or blocking an external IP run automatically. Destructive actions like `terminate_process` and `isolate_host` pause here for human sign-off.
- Click **Approve** on one item and **Reject** on another, and show the status change.

### 5. Show Playbooks & Active Safeguards (30 seconds — *Response & Playbooks* tab)
- Show the three YAML playbooks (`PB-001`, `PB-002`, `PB-003`) and the active state (`Blocked IPs`, `Isolated Hosts`, `Terminated PIDs`, `Open Tickets`).
- Mention allowlists: `127.0.0.1`, private/gateway IPs, PID 0/1/2, `systemd` and `sshd` can never be blocked or killed by automation.

### 6. Prove Tamper-Evident Security (30 seconds — *Audit Ledger* tab)
- Switch to **Audit Ledger** and click **Verify chain**.
- Point to the green result: every alert, playbook step and approval is hash-chained with `sha256(record + prev_hash)`, so any change in SQLite breaks the chain.

### 7. Show Model Benchmarks & Charts (40 seconds — *Model Benchmarks* tab)
- Switch to **Model Benchmarks**.
- Show the saved comparison table (hybrid ensemble accuracy `0.9833`, F1 `0.9906`, ROC-AUC `1.0` on the saved sample), the generated PNG charts, the SOAR operational metrics, and the local LLM benchmark.
- Explain why the architecture is two-tier: the detector and MITRE/IOC rules give the verdict and mapping; the LLM only writes the summary.

### 8. Optional CLI Proof (If Evaluator Asks for Tests)
```bash
.venv/bin/python -m pytest tests/test_ai_soar.py -v
```

---

## Part 3 — 10-Slide Final Presentation Structure

Use the saved charts in `results/charts/` and tables in `results/evaluation_summary.md` directly on your slides:

| Slide | Title | Key Points & Visuals |
| :---: | :--- | :--- |
| **1** | **Title Slide** | AI-Driven Security Orchestration, Automation & Response (`AI_SOAR_1`) · Team Names · Course/Department |
| **2** | **Problem Statement** | SOC alert fatigue, slow manual triage, disconnected detection and response tools, and prototypes that stop at detection. |
| **3** | **Project Goal** | Close the whole loop: Detect → Enrich → Score → Triage → Respond → Audit → Visualize. Local-first, safe by default. |
| **4** | **System Architecture** | Flask API + pipeline + SQLite + live Next.js dashboard. Diagram: event → detector → enricher → risk → triage → playbook → connectors → audit. |
| **5** | **Hybrid Detection Model** | 18 features per audit event, benign anomaly score, weighted 2-layer MLP, per-host 10-event sequence buffer, saved NumPy model, heuristic fallback. |
| **6** | **Detection Evaluation** | Embed **`results/charts/model_comparison.png`** and **`results/charts/confusion_matrix_hybrid.png`** plus the `results/model_comparison.csv` table (Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, FPR). |
| **7** | **Enrichment, Risk & Grounded Triage** | MITRE ATT&CK rules by syscall + context, local STIX/MISP IOC matching, transparent 0–100 risk formula, structured triage (verdict, severity, what happened, affected, evidence, ATT&CK, next steps), grounded LLM narration. |
| **8** | **SOAR Orchestration, Playbooks & Safeguards** | Three YAML playbooks, cooldown deduplication (`5.88×` compression), dry-run mode, IP/PID allowlists, HITL approval state machine, SHA-256 tamper-evident audit chain. |
| **9** | **Operational KPIs & Live Demo** | Embed **`results/charts/soar_operational_summary.png`** (attack detection `100%`, containment `85.01%`, MTTD `7.805 ms`, MTTR `7.484 ms`, `1,042` verified audit records) → switch to the live browser demo at `http://127.0.0.1:5000`. |
| **10** | **Limitations & Future Work** | Small sample benchmark, simulated containment actions, small local IOC list, in-memory event log, no login layer. Next: auth/RBAC, scheduled IOC refresh, analyst feedback, drift monitoring, live connector behind dry-run. |

---

## Part 4 — Top 6 Evaluator Questions & Crisp Answers

1. **Q: Why not let an LLM detect attacks directly?**
   - **A:** We measured it. A local `Qwen2.5-0.5B` model took about 4.3 s per alert on CPU and got only 1 of 5 verdicts right. The NumPy detector scores in milliseconds. LLMs are used only for grounded summaries of verified alerts.

2. **Q: How does the detector work without a GPU?**
   - **A:** Feature extraction and scoring use NumPy only. The saved model has an anomaly baseline, a small MLP and a short per-host sequence buffer. It runs on CPU in milliseconds.

3. **Q: Are the benchmark numbers from live traffic?**
   - **A:** No. They come from a small saved sample split and validate the full pipeline end to end. Re-running `soar/evaluate_soar.py` on new data updates the reports.

4. **Q: What stops automation from blocking localhost or killing `sshd`?**
   - **A:** Three layers in `soar/config.py`, `soar/connectors.py` and `soar/playbook_engine.py`: `SOAR_DRY_RUN=true` by default, hardcoded allowlists (`127.0.0.1`, private/gateway IPs, PID 0/1/2, `systemd`, `sshd`), and mandatory HITL approval for `terminate_process` and `isolate_host`.

5. **Q: How do you prove an attacker or insider did not alter your SOAR logs?**
   - **A:** `soar/audit.py` keeps an append-only SHA-256 hash chain. Changing one byte in SQLite breaks `GET /api/v1/audit/verify` at the exact tampered row. The test suite checks this.

6. **Q: How does the dashboard show that the system is working?**
   - **A:** The live dashboard shows KPI cards, MITRE and severity charts, a 3D system map with hover details and click-to-zoom, structured triage per alert, the approval queue, active containment state, model benchmarks and the audit ledger. It polls the API every 5 seconds.
