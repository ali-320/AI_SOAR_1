"""Local Flask REST API + Presentation-Ready Dark-Mode SOC Dashboard for AI-SOAR."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template_string, request, send_from_directory

from Preprocessing.preprocessor import parse_beth_csv_row
from soar import config
from soar.pipeline import AISOARPipeline
from soar.scenarios import (SCENARIO_BY_ID, build_custom_event, custom_options, list_scenarios, scenario_events)
from soar.system_view import alerts_to_events, build_system_view

RESULTS_DIR = config.BASE_DIR / "results"
UI_OUT_DIR = config.BASE_DIR / "ui" / "out"

DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>AI-SOAR Local SOC Command Center</title>
<style>
  :root { --bg:#080c14; --card:#111827; --card2:#0f172a; --border:#233046; --text:#e6edf7; --muted:#8fa0b8;
          --accent:#38bdf8; --ok:#22c55e; --warn:#f59e0b; --high:#f97316; --crit:#ef4444; --purple:#a78bfa; }
  * { box-sizing:border-box; margin:0; padding:0; font-family:Inter,system-ui,-apple-system,Segoe UI,sans-serif; }
  body { background:var(--bg); color:var(--text); padding:20px 24px; max-width:1400px; margin:0 auto; }
  header { display:flex; justify-content:space-between; align-items:center; margin-bottom:16px; flex-wrap:wrap; gap:12px; border-bottom:1px solid var(--border); padding-bottom:14px; }
  h1 { font-size:21px; letter-spacing:0.3px; }
  .subtitle { font-size:12px; color:var(--muted); margin-top:4px; }
  .badge { padding:4px 10px; border-radius:999px; font-size:12px; font-weight:600; background:#1e293b; border:1px solid var(--border); }
  .badge.ok { color:var(--ok); border-color:var(--ok); }
  .badge.warn { color:var(--warn); border-color:var(--warn); }
  button { background:var(--accent); color:#04101d; border:none; padding:8px 13px; border-radius:8px; font-weight:600; cursor:pointer; font-size:13px; }
  button:hover { opacity:0.9; }
  button.secondary { background:#1e293b; color:var(--text); border:1px solid #334155; }
  button.danger { background:#3f1414; color:#fca5a5; border:1px solid #7f1d1d; }
  button.btn-ok { background:var(--ok); color:#041a0d; padding:5px 10px; font-size:12px; }
  button.btn-rej { background:var(--crit); color:#fff; padding:5px 10px; font-size:12px; }
  .tabs { display:flex; gap:8px; margin-bottom:16px; flex-wrap:wrap; }
  .tab { background:#111827; color:var(--muted); border:1px solid var(--border); padding:8px 14px; border-radius:8px; font-size:13px; font-weight:600; cursor:pointer; }
  .tab.active { background:#1d2b44; color:var(--accent); border-color:var(--accent); }
  .panel { display:none; }
  .panel.active { display:block; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:12px; margin-bottom:16px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; }
  .kpi-label { color:var(--muted); font-size:11px; text-transform:uppercase; letter-spacing:0.5px; margin-bottom:6px; }
  .kpi-val { font-size:24px; font-weight:700; }
  section { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; margin-bottom:16px; }
  section h2 { font-size:14px; margin-bottom:10px; color:var(--accent); text-transform:uppercase; letter-spacing:0.5px; }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  th, td { text-align:left; padding:8px 10px; border-bottom:1px solid var(--border); vertical-align:top; }
  th { color:var(--muted); font-weight:600; font-size:12px; }
  .sev { padding:2px 8px; border-radius:6px; font-size:11px; font-weight:700; display:inline-block; }
  .sev-CRITICAL { background:#450a0a; color:#fca5a5; }
  .sev-HIGH { background:#431407; color:#fdba74; }
  .sev-MEDIUM { background:#422006; color:#fde047; }
  .sev-LOW { background:#0f291e; color:#86efac; }
  .mono { font-family:ui-monospace,Consolas,monospace; font-size:12px; color:#cbd5e1; }
  .small { font-size:12px; color:var(--muted); }
  .bar-bg { background:#1e293b; border-radius:6px; height:10px; width:100%; overflow:hidden; margin-top:4px; }
  .bar-fill { height:100%; border-radius:6px; }
  .two-col { display:grid; grid-template-columns:repeat(auto-fit,minmax(360px,1fr)); gap:14px; }
  .img-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:14px; }
  .img-grid img { width:100%; border-radius:8px; border:1px solid var(--border); background:#0f172a; }
</style>
</head>
<body>
<header>
  <div>
    <h1>AI-SOAR Local SOC Command Center</h1>
    <div class="subtitle" id="status-line">Loading local telemetry...</div>
  </div>
  <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
    <span class="badge ok" id="audit-badge">Audit: checking</span>
    <span class="badge" id="mode-badge">Mode: DRY_RUN</span>
    <button onclick="simulateAttack()">Simulate Attack Burst</button>
    <button style="background:#a78bfa;color:#080c14" onclick="replayBeth()">Replay BETH Stream (20)</button>
    <button class="secondary" onclick="refreshAll()">Refresh</button>
    <button class="danger" onclick="resetDemo()">Reset Demo</button>
  </div>
</header>

<div class="tabs">
  <button class="tab active" onclick="showTab('overview', this)">Overview & Alerts</button>
  <button class="tab" onclick="showTab('approvals', this)">HITL Approvals</button>
  <button class="tab" onclick="showTab('models', this)">Model Metrics & Charts</button>
  <button class="tab" onclick="showTab('response', this)">Response State & Playbooks</button>
  <button class="tab" onclick="showTab('audit', this)">SHA-256 Audit Ledger</button>
</div>

<div id="tab-overview" class="panel active">
  <div class="grid" id="kpis"></div>
  <div class="two-col">
    <section>
      <h2>Top MITRE ATT&CK Techniques</h2>
      <div id="mitre-bars" class="small">No detections yet.</div>
    </section>
    <section>
      <h2>Severity Distribution</h2>
      <div id="sev-bars" class="small">No detections yet.</div>
    </section>
  </div>
  <section>
    <h2>Detected Alerts & Automated Triage</h2>
    <table id="alerts-tbl"><thead><tr><th>Severity / Risk</th><th>Host / IP</th><th>Syscall / MITRE</th><th>Playbook</th><th>AI Triage Summary</th></tr></thead><tbody></tbody></table>
  </section>
</div>

<div id="tab-approvals" class="panel">
  <section>
    <h2>Human-in-the-Loop Approval Queue (Destructive Actions)</h2>
    <table id="approvals-tbl"><thead><tr><th>ID</th><th>Action</th><th>Host / PID</th><th>Alert</th><th>Status</th><th>Decision</th></tr></thead><tbody></tbody></table>
  </section>
</div>

<div id="tab-models" class="panel">
  <section>
    <h2>Saved Benchmark Results (results/evaluation_report.json)</h2>
    <div id="eval-meta" class="small" style="margin-bottom:10px;">Loading saved benchmark...</div>
    <table id="models-tbl"><thead><tr><th>Model (evil ground truth)</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>ROC-AUC</th><th>PR-AUC</th><th>FPR</th></tr></thead><tbody></tbody></table>
  </section>
  <section>
    <h2>Benchmark Visualizations</h2>
    <div class="img-grid">
      <div><div class="small" style="margin-bottom:6px;">Model Comparison</div><img src="/results/charts/model_comparison.png" alt="Model comparison chart" onerror="this.style.display='none'"></div>
      <div><div class="small" style="margin-bottom:6px;">Hybrid Ensemble Confusion Matrix</div><img src="/results/charts/confusion_matrix_hybrid.png" alt="Confusion matrix chart" onerror="this.style.display='none'"></div>
      <div><div class="small" style="margin-bottom:6px;">SOAR Operational KPIs</div><img src="/results/charts/soar_operational_summary.png" alt="SOAR operational KPIs chart" onerror="this.style.display='none'"></div>
    </div>
  </section>
  <section>
    <h2>Local Open-Source LLM Benchmark (Why Two-Tier Hybrid Wins)</h2>
    <div id="llm-bench" class="small">Loading local LLM benchmark...</div>
  </section>
</div>

<div id="tab-response" class="panel">
  <div class="two-col">
    <section>
      <h2>Loaded YAML Playbooks</h2>
      <table id="playbooks-tbl"><thead><tr><th>ID</th><th>Name</th><th>Min Severity</th><th>MITRE</th><th>Steps</th></tr></thead><tbody></tbody></table>
    </section>
    <section>
      <h2>Active Containment State (DRY_RUN Safe)</h2>
      <div id="state-summary" class="small">Loading state...</div>
    </section>
  </div>
</div>

<div id="tab-audit" class="panel">
  <section>
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
      <h2 style="margin:0;">Append-Only SHA-256 Hash-Chained Audit Log</h2>
      <button class="secondary" onclick="verifyAudit()">Verify Chain Integrity</button>
    </div>
    <div id="audit-verify-msg" class="small" style="margin-bottom:10px;"></div>
    <table id="audit-tbl"><thead><tr><th>ID</th><th>Actor</th><th>Event Type</th><th>Entity</th><th>Hash (prefix)</th></tr></thead><tbody></tbody></table>
  </section>
</div>

<script>
function showTab(name, btn) {
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  btn.classList.add('active');
}

function renderBars(elId, obj, colorMap) {
  const entries = Object.entries(obj || {});
  if (!entries.length) { document.getElementById(elId).innerHTML = '<span class="small">No alerts recorded yet.</span>'; return; }
  const maxVal = Math.max(...entries.map(([,v]) => v), 1);
  document.getElementById(elId).innerHTML = entries.map(([k, v]) => {
    const pct = Math.round((v / maxVal) * 100);
    const col = (colorMap && colorMap[k]) || '#38bdf8';
    return `<div style="margin-bottom:8px;">
      <div style="display:flex;justify-content:space-between;"><span>${k}</span><span class="mono">${v}</span></div>
      <div class="bar-bg"><div class="bar-fill" style="width:${pct}%;background:${col};"></div></div>
    </div>`;
  }).join('');
}

async function refreshAll() {
  const [m, a, p, st, pbs, aud, res, llmB] = await Promise.all([
    fetch('/api/v1/metrics').then(r => r.json()),
    fetch('/api/v1/alerts?limit=40').then(r => r.json()),
    fetch('/api/v1/approvals').then(r => r.json()),
    fetch('/api/v1/state').then(r => r.json()),
    fetch('/api/v1/playbooks').then(r => r.json()),
    fetch('/api/v1/audit?limit=40').then(r => r.json()),
    fetch('/api/v1/results').then(r => r.json()),
    fetch('/api/v1/llm-benchmark').then(r => r.json())
  ]);
  const llmLabel = m.llm_backend === 'ollama' ? `Ollama (${m.ollama_model})`
                 : m.llm_backend === 'llama_cpp' ? `llama.cpp local server`
                 : 'Deterministic Fallback (Offline)';
  document.getElementById('status-line').textContent =
    `Detector: ${m.detector_engine} | LLM: ${llmLabel} | Playbooks: ${m.playbooks_loaded} | IOCs: ${m.iocs_loaded}`;
  const ab = document.getElementById('audit-badge');
  ab.textContent = m.audit_integrity.valid ? `Audit Chain OK (${m.audit_integrity.total_records})` : 'Audit Chain BROKEN!';
  ab.className = 'badge ' + (m.audit_integrity.valid ? 'ok' : 'warn');
  document.getElementById('mode-badge').textContent = m.dry_run ? 'Mode: DRY_RUN' : 'Mode: ENFORCE';

  const kpis = [
    ['Events Processed', m.events_processed],
    ['Alerts Raised', m.total_alerts],
    ['Suppressed (Dedup)', m.suppressed_alerts],
    ['Blocked IPs', m.blocked_ips_count],
    ['Pending Approvals', m.pending_approvals_count],
    ['Tickets Created', m.tickets_count],
    ['MTTD (avg)', m.mttd_ms + ' ms'],
    ['MTTR (avg)', m.mttr_ms + ' ms']
  ];
  document.getElementById('kpis').innerHTML = kpis.map(([l,v]) =>
    `<div class="card"><div class="kpi-label">${l}</div><div class="kpi-val">${v}</div></div>`
  ).join('');

  renderBars('mitre-bars', m.top_mitre_techniques);
  renderBars('sev-bars', m.severity_breakdown, {CRITICAL:'#ef4444', HIGH:'#f97316', MEDIUM:'#f59e0b', LOW:'#22c55e'});

  document.querySelector('#alerts-tbl tbody').innerHTML = a.length ? a.map(x => `
    <tr>
      <td><span class="sev sev-${x.severity}">${x.severity}</span><div class="mono">${x.risk_score}/100</div></td>
      <td><div>${x.host}</div><div class="mono">${x.source_ip}</div></td>
      <td><div class="mono">${x.event_name} (${x.process_name})</div><div class="small">${x.primary_technique} — ${x.primary_tactic}</div></td>
      <td><div class="mono">${x.playbook?.playbook_id || '-'}</div><div class="small">${x.playbook?.state || '-'}</div></td>
      <td class="small">${x.triage?.summary || ''}</td>
    </tr>`).join('') : '<tr><td colspan="5" class="small">No alerts yet. Click "Simulate Attack Burst" to run an automated detection & response cycle.</td></tr>';

  document.querySelector('#approvals-tbl tbody').innerHTML = p.length ? p.map(x => `
    <tr>
      <td class="mono">${x.approval_id}</td>
      <td class="mono">${x.action}</td>
      <td>${x.alert.host} (PID ${x.alert.pid})</td>
      <td><span class="sev sev-${x.alert.severity}">${x.alert.severity}</span> ${x.alert.primary_technique}</td>
      <td>${x.status}</td>
      <td>${x.status === 'PENDING'
        ? `<button class="btn-ok" onclick="decide('${x.approval_id}',true)">Approve</button>
           <button class="btn-rej" onclick="decide('${x.approval_id}',false)">Reject</button>`
        : `<span class="small">${x.decided_by || ''}</span>`}</td>
    </tr>`).join('') : '<tr><td colspan="6" class="small">No approvals queued yet.</td></tr>';

  document.querySelector('#playbooks-tbl tbody').innerHTML = pbs.map(pb => `
    <tr>
      <td class="mono">${pb.id}</td>
      <td>${pb.name}</td>
      <td><span class="sev sev-${pb.min_severity}">${pb.min_severity}</span></td>
      <td class="mono">${(pb.mitre_techniques || []).join(', ')}</td>
      <td class="small">${(pb.steps || []).map(s => s.action + (s.require_approval ? ' [HITL]' : '')).join(' → ')}</td>
    </tr>`).join('');

  document.getElementById('state-summary').innerHTML = `
    <div style="margin-bottom:8px;"><strong>Blocked IPs (${st.blocked_ips.length}):</strong> <span class="mono">${st.blocked_ips.map(x=>x.ip).join(', ') || 'None'}</span></div>
    <div style="margin-bottom:8px;"><strong>Isolated Hosts (${st.isolated_hosts.length}):</strong> <span class="mono">${st.isolated_hosts.map(x=>x.host).join(', ') || 'None'}</span></div>
    <div style="margin-bottom:8px;"><strong>Terminated PIDs (${st.terminated_pids.length}):</strong> <span class="mono">${st.terminated_pids.map(x=>x.host+':'+x.pid).join(', ') || 'None'}</span></div>
    <div><strong>Open Tickets (${st.tickets.length}):</strong> <span class="mono">${st.tickets.map(x=>x.ticket_id).join(', ') || 'None'}</span></div>
  `;

  document.querySelector('#audit-tbl tbody').innerHTML = aud.map(r => `
    <tr>
      <td class="mono">${r.id}</td>
      <td class="mono">${r.actor}</td>
      <td class="mono">${r.event_type}</td>
      <td class="mono">${r.entity_id}</td>
      <td class="mono">${r.record_hash.slice(0, 16)}...</td>
    </tr>`).join('');

  if (res && res.detection_comparison_on_test_evil) {
    document.getElementById('eval-meta').textContent = `Dataset: ${res.dataset_dir} | Generated: ${res.generated_at_utc}`;
    document.querySelector('#models-tbl tbody').innerHTML = Object.entries(res.detection_comparison_on_test_evil).map(([k, v]) => `
      <tr>
        <td class="mono">${k}</td>
        <td>${v.accuracy.toFixed(4)}</td><td>${v.precision.toFixed(4)}</td><td>${v.recall.toFixed(4)}</td>
        <td><strong>${v.f1.toFixed(4)}</strong></td><td>${v.roc_auc ?? 'N/A'}</td><td>${v.pr_auc ?? 'N/A'}</td><td>${v.fpr.toFixed(4)}</td>
      </tr>`).join('');
  } else {
    document.getElementById('eval-meta').textContent = 'No saved results yet — run: python soar/evaluate_soar.py';
  }

  if (llmB && llmB.model) {
    document.getElementById('llm-bench').innerHTML = `
      <div style="margin-bottom:6px;"><strong>Tested Local Model:</strong> <span class="mono">${llmB.model}</span> (${llmB.runtime})</div>
      <div style="margin-bottom:6px;">Load: <span class="mono">${llmB.load_time_s}s</span> | Avg Latency: <span class="mono">${llmB.avg_latency_s}s/alert</span> | Valid JSON: <span class="mono">${llmB.valid_json_rate}</span> | Verdict Acc: <span class="mono">${llmB.verdict_accuracy}</span> | MITRE Acc: <span class="mono">${llmB.mitre_mapping_accuracy}</span></div>
      <div><strong>Architectural Takeaway:</strong> Sub-1B general LLMs hallucinate benign verdicts on raw alerts. Therefore AI-SOAR uses <strong>ML/DL + STIX for verified detection & MITRE IDs</strong>, and reserves local LLMs (recommended: <strong>Cisco Foundation-Sec-8B-Instruct Q4_K_M</strong> or <strong>Qwen2.5-3B-Instruct</strong>) strictly for grounded SOC analyst summaries.</div>
    `;
  } else {
    document.getElementById('llm-bench').textContent = 'No local LLM benchmark file found.';
  }
}

async function simulateAttack() { await fetch('/api/v1/simulate', {method:'POST'}); await refreshAll(); }
async function replayBeth() { await fetch('/api/v1/replay?limit=20', {method:'POST'}); await refreshAll(); }
async function resetDemo() { await fetch('/api/v1/reset', {method:'POST'}); await refreshAll(); }
async function verifyAudit() {
  const v = await fetch('/api/v1/audit/verify').then(r => r.json());
  document.getElementById('audit-verify-msg').innerHTML = v.valid
    ? `<span style="color:#22c55e;">VERIFIED: All ${v.total_records} SHA-256 hash-chained records are intact. Head: <span class="mono">${v.head_hash.slice(0,24)}...</span></span>`
    : `<span style="color:#ef4444;">TAMPERING DETECTED at record #${v.broken_at_id}: ${v.reason}</span>`;
}
async function decide(id, approve) {
  await fetch(`/api/v1/approvals/${id}/decide`, {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({approve, actor:'local-analyst', note:'Dashboard decision'})
  });
  await refreshAll();
}

refreshAll();
setInterval(refreshAll, 6000);
</script>
</body>
</html>
"""


def create_app(pipeline: AISOARPipeline | None = None) -> Flask:
    app = Flask(__name__)
    pipe = pipeline or AISOARPipeline()

    @app.route("/")
    def index():
        if (UI_OUT_DIR / "index.html").exists():
            return send_from_directory(str(UI_OUT_DIR), "index.html")
        return render_template_string(DASHBOARD_HTML)

    @app.route("/results/charts/<path:filename>")
    def serve_chart(filename: str):
        return send_from_directory(str(RESULTS_DIR / "charts"), filename)

    @app.route("/api/v1/health")
    def health():
        return jsonify({"status": "ok", "dry_run": pipe.connectors.dry_run})

    @app.route("/api/v1/metrics")
    def metrics():
        return jsonify(pipe.get_metrics())

    @app.route("/api/v1/results")
    def results():
        report_path = RESULTS_DIR / "evaluation_report.json"
        if not report_path.exists():
            return jsonify({})
        with open(report_path, "r", encoding="utf-8") as f:
            return jsonify(json.load(f))

    @app.route("/api/v1/llm-benchmark")
    def llm_benchmark():
        p = RESULTS_DIR / "open_source_llm_benchmark.json"
        if not p.exists():
            return jsonify({})
        with open(p, "r", encoding="utf-8") as f:
            return jsonify(json.load(f))

    @app.route("/api/v1/scenarios")
    def scenarios():
        return jsonify(list_scenarios())

    @app.route("/api/v1/mitre")
    def mitre_list():
        return jsonify(pipe.mitre_list())

    @app.route("/api/v1/mitre/<path:technique_id>")
    def mitre_detail(technique_id: str):
        key = str(technique_id or "UNKNOWN").upper()
        known = pipe.mitre_list()
        known_ids = {str(item.get("id")) for item in known}
        if key not in known_ids and key != "UNKNOWN":
            return jsonify({"error": f"Unknown MITRE technique: {technique_id}"}), 404
        return jsonify(pipe.mitre_detail(key))

    @app.route("/api/v1/custom-simulation/options")
    def custom_simulation_options():
        events = pipe.list_events(limit=500)
        alerts = pipe.list_alerts(limit=300)
        known_apps = sorted({str(e.get("process")) for e in events if e.get("process")} | {str(a.get("process_name")) for a in alerts if a.get("process_name")})
        known_hosts = sorted({str(e.get("host")) for e in events if e.get("host")} | {str(a.get("host")) for a in alerts if a.get("host")})
        known_ips = set(pipe.enricher.ioc_ips.keys())
        for e in events:
            if e.get("addr"):
                known_ips.add(str(e.get("addr")))
            if e.get("source_ip"):
                src = str(e.get("source_ip"))
                try:
                    import ipaddress
                    ip = ipaddress.ip_address(src)
                    if not ip.is_private and not ip.is_loopback:
                        known_ips.add(src)
                except ValueError:
                    pass
        return jsonify(custom_options(known_apps=known_apps, known_hosts=known_hosts, known_ips=sorted(known_ips)))

    @app.route("/api/v1/custom-events", methods=["POST"])
    def custom_event():
        payload = request.get_json(silent=True) or {}
        if isinstance(payload, dict) and "step" in payload:
            spec = payload.get("step")
        else:
            spec = payload
        try:
            event = build_custom_event(spec, now=time.time())
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        result = pipe.process_event(event)
        return jsonify({"event": event, "result": result})

    @app.route("/api/v1/system")
    def system_view():
        events = pipe.list_events(limit=500)
        if not events:
            events = alerts_to_events(pipe.list_alerts(limit=300))
        return jsonify(build_system_view(events=events, metrics=pipe.get_metrics()))

    @app.route("/api/v1/replay", methods=["POST"])
    def replay():
        limit = min(100, max(1, int(request.args.get("limit", 20))))
        csv_candidates = [
            config.BASE_DIR / "Preprocessing" / "archive_sample" / "labelled_testing_data.csv",
            config.BASE_DIR / "Preprocessing" / "archive" / "labelled_testing_data.csv",
        ]
        csv_path = next((p for p in csv_candidates if p.exists()), None)
        if csv_path is None:
            return jsonify({"error": "No BETH testing CSV found. Run scripts/generate_sample_beth.py first."}), 404
        df = pd.read_csv(csv_path).fillna("").head(limit)
        alerted = 0
        for row in df.to_dict(orient="records"):
            res = pipe.process_event(parse_beth_csv_row(row))
            if res.get("alerted"):
                alerted += 1
        return jsonify({"replayed": len(df), "alerted": alerted, "source": csv_path.name})

    @app.route("/api/v1/playbooks")
    def playbooks():
        return jsonify(pipe.playbook_engine.playbooks)

    @app.route("/api/v1/alerts")
    def alerts():
        limit = min(500, int(request.args.get("limit", 100)))
        return jsonify(pipe.list_alerts(limit=limit))

    @app.route("/api/v1/events", methods=["POST"])
    def ingest_event():
        payload = request.get_json(silent=True) or {}
        if not isinstance(payload, dict) or "details" not in payload:
            return jsonify({"error": "Invalid event payload; expected standardized BETH JSON with 'details'."}), 400
        return jsonify(pipe.process_event(payload))

    @app.route("/api/v1/simulate", methods=["POST"])
    def simulate():
        now = time.time()
        body = request.get_json(silent=True) or {}
        scenario_id = body.get("scenario") if isinstance(body, dict) else None
        if scenario_id:
            if scenario_id not in SCENARIO_BY_ID:
                return jsonify({"error": f"Unknown scenario: {scenario_id}"}), 400
            results_list = [pipe.process_event(ev) for ev in scenario_events(scenario_id, now)]
            alerted = sum(1 for r in results_list if r.get("alerted"))
            return jsonify({"simulated": len(results_list), "alerted": alerted, "scenario": scenario_id, "results": results_list})
        demo_events = [
            {
                "timestamp": now,
                "source_ip": "10.100.1.26",
                "threat_type": "Privilege Operation",
                "details": {
                    "hostName": "ip-10-100-1-26",
                    "processName": "bash",
                    "processId": 2410,
                    "parentProcessId": 1200,
                    "userId": 0,
                    "eventId": 105,
                    "eventName": "setuid",
                    "mountNamespace": 4026532200,
                    "stackAddresses": [14001, 14002, 14003],
                    "stackDepth": 3,
                    "argsNum": 1,
                    "returnValue": 0,
                    "args": [{"name": "uid", "value": "0"}],
                },
            },
            {
                "timestamp": now + 0.5,
                "source_ip": "185.100.87.84",
                "threat_type": "File Access",
                "details": {
                    "hostName": "ip-10-100-1-26",
                    "processName": "cat",
                    "processId": 2415,
                    "parentProcessId": 2410,
                    "userId": 0,
                    "eventId": 257,
                    "eventName": "openat",
                    "mountNamespace": 4026532200,
                    "stackAddresses": [14001, 14002],
                    "stackDepth": 2,
                    "argsNum": 2,
                    "returnValue": -13,
                    "args": [{"name": "pathname", "value": "/etc/shadow"}],
                },
            },
            {
                "timestamp": now + 1.1,
                "source_ip": "185.100.87.84",
                "threat_type": "Network Connection",
                "details": {
                    "hostName": "ip-10-100-1-42",
                    "processName": "curl",
                    "processId": 3102,
                    "parentProcessId": 1200,
                    "userId": 1000,
                    "eventId": 42,
                    "eventName": "connect",
                    "mountNamespace": 4026531840,
                    "stackAddresses": [14005],
                    "stackDepth": 1,
                    "argsNum": 2,
                    "returnValue": -111,
                    "args": [{"name": "addr", "value": "185.100.87.84"}],
                },
            },
        ]
        results_list = [pipe.process_event(ev) for ev in demo_events]
        return jsonify({"simulated": len(results_list), "results": results_list})

    @app.route("/api/v1/reset", methods=["POST"])
    def reset():
        return jsonify(pipe.reset_demo_state())

    @app.route("/api/v1/approvals")
    def approvals():
        status = request.args.get("status")
        return jsonify(pipe.playbook_engine.list_approvals(status=status))

    @app.route("/api/v1/approvals/<approval_id>/decide", methods=["POST"])
    def decide(approval_id: str):
        body = request.get_json(silent=True) or {}
        approve = bool(body.get("approve", False))
        actor = str(body.get("actor", "soc-analyst"))
        note = str(body.get("note", ""))
        res = pipe.playbook_engine.decide_approval(approval_id, approve=approve, actor=actor, note=note)
        return jsonify(res), (200 if res.get("ok") else 404)

    @app.route("/api/v1/state")
    def state():
        return jsonify(pipe.connectors.get_state_summary())

    @app.route("/api/v1/audit")
    def audit():
        limit = min(500, int(request.args.get("limit", 100)))
        return jsonify(pipe.audit.list_recent(limit=limit))

    @app.route("/api/v1/audit/verify")
    def audit_verify():
        return jsonify(pipe.audit.verify_integrity())

    @app.route("/<path:filename>")
    def ui_asset(filename: str):
        if UI_OUT_DIR.exists():
            candidate = (UI_OUT_DIR / filename).resolve()
            try:
                candidate.relative_to(UI_OUT_DIR.resolve())
            except ValueError:
                return jsonify({"error": "Not found"}), 404
            if candidate.is_file():
                return send_from_directory(str(UI_OUT_DIR), filename)
            index_file = UI_OUT_DIR / "index.html"
            if index_file.exists():
                return send_from_directory(str(UI_OUT_DIR), "index.html")
        return jsonify({"error": "Not found"}), 404

    return app


def main():
    host = os.getenv("SOAR_HOST", "127.0.0.1")
    port = int(os.getenv("SOAR_PORT", "5000"))
    app = create_app()
    print(f"[+] AI-SOAR Local SOC Dashboard running on http://{host}:{port}")
    app.run(host=host, port=port, debug=False)


if __name__ == "__main__":
    main()
