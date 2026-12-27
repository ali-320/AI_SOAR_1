# AI-SOAR — Final Presentation Outline & Evaluator Demo Guide

Everything you need to create your final slides and run a smooth, impressive **5-minute live demo** locally on your laptop (no Docker, no cloud APIs, no internet needed during the presentation).

---

## Part 1 — How to Run the Project Before the Evaluator Arrives (2 Minutes)

### Step 1: Open PowerShell in the project folder
```powershell
cd E:\AI_SOAR\AI_SOAR_1
.\start_local.ps1
```
Wait until you see:
```text
[+] AI-SOAR Local SOC Dashboard running on http://127.0.0.1:5000
```

### Step 2 (Optional): Enable Live Local Open-Source LLM Narration
If you want to show a **real local LLM** running on your CPU alongside the dashboard, open a **second** PowerShell window and run:
```powershell
E:\AI_SOAR\llama_bin\llama-server.exe -m E:\AI_SOAR\models_cache\qwen2.5-0.5b-instruct-q4_k_m.gguf --host 127.0.0.1 --port 18088 -c 1024
```
*(Or replace the `.gguf` path with `Foundation-Sec-8B-Instruct-Q4_K_M.gguf` or `Qwen2.5-3B-Instruct-Q4_K_M.gguf` once downloaded.)*
Refresh the dashboard — the top subtitle automatically switches to **`LLM: llama.cpp local server`**.

### Step 3: Open the Dashboard in Browser
Go to: **`http://127.0.0.1:5000`**
Click **Reset Demo** once so the dashboard starts completely clean (`0` alerts) right before the evaluator sits down.

---

## Part 2 — 5-Minute Live Demo Script for the Evaluator

Follow this exact sequence in front of the evaluator:

### 1. Explain the Architecture (30 seconds — *Overview & Alerts* tab)
- Point to the header status line:
  - `Detector: local-hybrid-numpy` (trained on BETH-schema syscall data)
  - `Mode: DRY_RUN` (safe containment simulation — logs exact `iptables` / `kill -9` commands without locking out the host)
  - `Audit Chain OK` (SHA-256 hash-chained SQLite ledger)

### 2. Trigger Live Attack Detection & Automated Response (60 seconds)
- Click **Simulate Attack Burst** (top right).
- Immediately show what just happened automatically in milliseconds:
  - **3 events detected** across a realistic attack chain:
    1. `setuid` privilege escalation → mapped to **MITRE `T1548`** (`PB-001`)
    2. `openat /etc/shadow` with negative syscall return `-13` (`EACCES`) + MISP IOC `185.100.87.84` → mapped to **MITRE `T1552`** (`PB-002`, `CRITICAL`)
    3. `connect` to C2 IOC `185.100.87.84:4444` → mapped to **MITRE `T1071`** (`PB-003`)
  - Show the **KPI cards** updating (`MTTD`, `MTTR`, `Blocked IPs`, `Tickets Created`, `Pending Approvals`), the **Top MITRE ATT&CK Techniques** bars, and the **AI Triage Summary** column.

### 3. Show Alert Compression / Dedup on a Real Stream (45 seconds)
- Click **Replay BETH Stream (20)** (purple button in header).
- Point out **`Suppressed (Dedup)`**: instead of spamming 20 redundant firewall rules during an attack burst, the playbook engine's cooldown deduplication suppresses repeat bursts automatically while still logging every alert!

### 4. Demonstrate Human-in-the-Loop (HITL) Governance (45 seconds — *HITL Approvals* tab)
- Switch to the **HITL Approvals** tab.
- Explain: *"Low/reversible actions like creating tickets and temporarily blocking an external IP execute automatically; destructive actions like `terminate_process` and `isolate_host` pause here for human sign-off."*
- Click **Approve** on one item and **Reject** on another → show the status change immediately.

### 5. Show Playbooks & Active Safeguards (30 seconds — *Response State & Playbooks* tab)
- Show the 3 declarative YAML playbooks (`PB-001`, `PB-002`, `PB-003`) and **Active Containment State** (`Blocked IPs`, `Isolated Hosts`, `Terminated PIDs`, `Open Tickets`).
- Mention allowlist safeguards: `127.0.0.1`, gateway IPs, `PID 1`, and `sshd` can **never** be blocked or killed by automation.

### 6. Prove Tamper-Evident Security (30 seconds — *SHA-256 Audit Ledger* tab)
- Switch to **SHA-256 Audit Ledger** and click **Verify Chain Integrity**.
- Point to the green confirmation: every alert, playbook step, and analyst approval is hash-chained (`sha256(record + prev_hash)`), so any post-hoc tampering in SQLite is immediately detected.

### 7. Show Real Model Benchmarks & Charts (40 seconds — *Model Metrics & Charts* tab)
- Switch to **Model Metrics & Charts**.
- Show the comparison table (**Naive Baseline `0.12` Acc / `0.00` F1 → Improved Hybrid Ensemble `0.9833` Acc / `0.9906` F1 / `1.0` ROC-AUC**), the 3 generated PNG charts, and the **Local Open-Source LLM Benchmark** explaining *why* we chose a **2-tier hybrid architecture**.

### 8. Optional CLI Proof (If Evaluator Asks for Tests / Teammate's `test` Branch)
- Run automated tests live in PowerShell:
  ```powershell
  python -m pytest tests/test_ai_soar.py -v
  ```
- Show the `test` branch ELK/TensorFlow pipeline tests (if asked about teammate's branch):
  ```powershell
  cd E:\AI_SOAR\AI_SOAR_1_test
  .\.venv\Scripts\python.exe -m pytest tests/unit -q
  .\.venv\Scripts\python.exe -m pytest tests/integration/test_model_artifacts.py --run-integration -v
  ```

---

## Part 3 — 10-Slide Final Presentation Structure

Use the saved charts in `results/charts/` and tables in `results/evaluation_summary.md` directly on your slides:

| Slide | Title | Key Points & Visuals |
| :---: | :--- | :--- |
| **1** | **Title Slide** | AI-Driven Security Orchestration, Automation & Response (`AI_SOAR_1`) · Team Names · Course/Department |
| **2** | **Problem Statement** | SOC alert fatigue, slow manual triage, disconnected SIEM/Threat Intel/ML prototypes, and why the initial BETH DL prototype only scored `~0.16` accuracy. |
| **3** | **Root-Cause Diagnosis of Original Prototype** | 5 concrete bugs found & fixed: (1) BETH extreme benign-train / attack-test class shift + unweighted BCE, (2) `"-1".isdigit() == False` zeroing out Linux syscall errors, (3) 40%+ TF-IDF noise tokens (`0x7ffc...` pointers & PIDs), (4) unaligned FNN/CNN/LSTM ensemble + data-leaked K-Means, (5) missing OAR (Orchestration, Automation, Response). |
| **4** | **System Architecture (2-Tier Hybrid AI-SOAR)** | End-to-end flow: Ingestion → Feature Pipeline → ML/DL Detection → MITRE ATT&CK & STIX/MISP Enrichment → 0–100 Risk Scoring → Grounded Local LLM Triage → YAML Playbooks + HITL → SHA-256 Audit Ledger + SOC Dashboard (+ optional ELK stack). |
| **5** | **Upgraded ML & Deep Learning Pipeline** | Signed syscall return parsing, 14–18 domain features, leak-free `joblib` artifacts, `float32` aligned sequences, Focal Loss + Class Weights, BatchNorm FNN / Dual-Pool 1D-CNN / BiLSTM + benign-only Autoencoder for OOD attacks. |
| **6** | **Detection Model Evaluation** | Embed **`results/charts/model_comparison.png`** & **`results/charts/confusion_matrix_hybrid.png`** + `results/model_comparison.csv` table (Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, FPR). |
| **7** | **Open-Source AI Model Selection (Empirical Study)** | Compare open-source models for both tiers: `HistGradientBoosting`/`LogisticRegression`/`MLP` vs shipped `.h5` & `IsolationForest`; local `Qwen2.5-0.5B` (`1/5` verdict acc, proving sub-1B LLMs must NOT make verdicts) → Recommend **Cisco `Foundation-Sec-8B-Instruct` (Q4_K_M)** or **`Qwen2.5-3B-Instruct`** strictly as grounded SOC narrators. |
| **8** | **SOAR Orchestration, Playbooks & InfoSec Safeguards** | Show YAML playbooks (`PB-001`, `PB-002`, `PB-003`), cooldown deduplication (`5.88x`), Dry-Run mode, IP/PID allowlists, HITL approval state machine, and SHA-256 tamper-evident audit chain. |
| **9** | **Operational SOAR KPIs & Live Demo** | Embed **`results/charts/soar_operational_summary.png`** (`100%` evil detection, `85%` containment, `30ms` MTTD, `29ms` MTTR, `1,042` verified audit records) → **Switch to Live Browser Demo (`http://127.0.0.1:5000`)**. |
| **10** | **Limitations, Honesty & Future Work** | Transparent note on synthetic sample vs. full 8M-row Kaggle BETH retraining (`Preprocessing/archive/`), optional Docker ELK/Kibana integration (`test` branch), active-learning feedback loop, and live EDR/firewall connectors. |

---

## Part 4 — Top 6 Evaluator Questions & Crisp Answers

1. **Q: Why did your old models get `0.16` accuracy, and why is accuracy alone misleading?**
   - **A:** In the BETH dataset, training is ~99% benign while testing is ~84% malicious (`evil=1`). An unweighted classifier predicts `0` for everything and gets `1 - 0.84 = 0.16` accuracy (and `0.00` F1/Recall). We switched to **Precision, Recall, F1, ROC-AUC, PR-AUC, and Confusion Matrix**, fixed negative syscall return parsing, removed hex-pointer noise from TF-IDF, and added class weighting / focal loss + a benign-only Autoencoder.
2. **Q: Are these benchmark numbers from the full 8-million-row Kaggle BETH dataset?**
   - **A:** Be 100% honest (evaluators respect scientific rigor!): The saved `results/` benchmark validates the full pipeline on our **BETH-schema sample split** (`train` 1.3% evil → `test` 87.8% evil) that replicates BETH's exact schema and distribution shift. The upgraded TensorFlow & `evaluate_soar.py` scripts accept the full Kaggle BETH CSVs directly in `Preprocessing/archive/` with zero code changes.
3. **Q: Why didn't you let an LLM directly detect attacks instead of ML/DL models?**
   - **A:** Two empirical reasons we measured on this machine: (1) **Speed**: ML scores events in ~0.03–30 ms vs. ~4,300 ms per event for an LLM on CPU (100x+ slower). (2) **Reliability**: Our local `Qwen2.5-0.5B` test achieved `5/5` JSON formatting but only `1/5` verdict accuracy. So ML + STIX handles detection/MITRE mapping, and an LLM (`Foundation-Sec-8B` / `Qwen2.5-3B`) only summarizes verified alerts.
4. **Q: What stops your automated SOAR from accidentally blocking `localhost` or killing `sshd`?**
   - **A:** Three layers of defense in `soar/config.py`, `soar/connectors.py`, and `soar/playbook_engine.py`: (1) `SOAR_DRY_RUN=true` by default, (2) hardcoded allowlists (`127.0.0.1`, gateway IPs, PID `0/1/2`, `systemd`, `sshd`), and (3) mandatory Human-in-the-Loop approval (`require_approval: true`) for `terminate_process` and `isolate_host`.
5. **Q: How do you prove an attacker or rogue insider didn't alter your SOAR logs?**
   - **A:** `soar/audit.py` maintains an append-only **SHA-256 hash chain** (`record_hash = sha256(ts | actor | event_type | entity_id | payload | prev_hash)`). Modifying even 1 byte in SQLite breaks `GET /api/v1/audit/verify` at the exact tampered row ID (verified in `tests/test_ai_soar.py`).
6. **Q: How does this connect to the ELK stack (`nai_stix/`) and your teammate's `test` branch?**
   - **A:** The `test` branch (`E:\AI_SOAR\AI_SOAR_1_test`) provides the Docker ELK + Logstash + Kibana ingestion/dashboard stack (`95` unit + `5` TensorFlow `.h5` artifact tests verified passing), while `main` (`E:\AI_SOAR\AI_SOAR_1`) adds the local-first SOAR orchestration engine, YAML playbooks, HITL approval queue, upgraded ML/DL pipeline, and standalone SOC Command Center that works with or without Docker.
