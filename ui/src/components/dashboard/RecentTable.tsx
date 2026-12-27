"use client";

import { ChevronDown, ChevronRight, Search } from "lucide-react";
import { useMemo, useState } from "react";

import { Badge } from "@/components/ui/Badge";
import type { AlertRecord, Severity, SystemEvent } from "@/lib/api";
import {
  formatDateTime,
  formatScore,
  formatTime,
  SEVERITY_ORDER,
  severityTone,
} from "@/lib/format";
import { cx } from "@/lib/utils";

type Mode = "events" | "alerts";

function KeyValues({ rows }: { rows: Array<{ label: string; value: string }> }) {
  return (
    <dl className="grid grid-cols-2 gap-x-4 gap-y-2 sm:grid-cols-3 lg:grid-cols-4">
      {rows.map((r) => (
        <div key={r.label} className="min-w-0">
          <dt className="text-[9px] font-semibold uppercase tracking-wider text-gray-400 dark:text-gray-500">
            {r.label}
          </dt>
          <dd
            className="truncate font-mono text-[11px] text-gray-700 dark:text-gray-200"
            title={r.value}
          >
            {r.value || "-"}
          </dd>
        </div>
      ))}
    </dl>
  );
}

function FactorBars({ factors }: { factors: Record<string, number> }) {
  const entries = Object.entries(factors || {});
  if (!entries.length) return null;
  const max = Math.max(1, ...entries.map(([, v]) => Number(v) || 0));
  return (
    <div className="grid gap-1.5 sm:grid-cols-2 lg:grid-cols-3">
      {entries.map(([k, v]) => {
        const pct = Math.min(100, (Number(v) / max) * 100);
        return (
          <div key={k}>
            <div className="mb-0.5 flex items-center justify-between text-[10px] text-gray-500 dark:text-gray-400">
              <span className="truncate">{k.replace(/_/g, " ")}</span>
              <span className="font-mono text-gray-700 dark:text-gray-200">{formatScore(v)}</span>
            </div>
            <div className="h-1.5 w-full overflow-hidden rounded-full bg-gray-200/80 dark:bg-gray-800">
              <div
                className="h-full rounded-full bg-indigo-500"
                style={{ width: `${Math.max(3, pct)}%` }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}

function EventDetails({ event }: { event: SystemEvent }) {
  const detection = event.detection || {};
  const detectionRows = Object.entries(detection)
    .filter(([, v]) => typeof v === "number")
    .map(([k, v]) => ({ label: k, value: formatScore(Number(v)) }));
  return (
    <div className="space-y-4">
      <KeyValues
        rows={[
          { label: "Host", value: event.host },
          { label: "Source IP", value: event.source_ip },
          { label: "Process", value: event.process },
          { label: "PID", value: String(event.pid) },
          { label: "User ID", value: String(event.user_id) },
          { label: "Syscall", value: event.event_name },
          { label: "Return value", value: String(event.return_value ?? "-") },
          { label: "Path", value: event.path || "-" },
          { label: "Address", value: event.addr || "-" },
          { label: "Port", value: event.port || "-" },
          { label: "Technique", value: `${event.technique || "-"} ${event.technique_name ? `— ${event.technique_name}` : ""}` },
          { label: "Tactic", value: event.tactic || "-" },
          { label: "Alert ID", value: event.alert_id || "-" },
          { label: "Playbook", value: event.playbook_id || "-" },
          { label: "Playbook state", value: event.playbook_state || "-" },
          { label: "Triage engine", value: event.triage_engine || "-" },
        ]}
      />
      {event.args && event.args.length > 0 && (
        <div>
          <h5 className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-gray-400 dark:text-gray-500">
            Syscall arguments
          </h5>
          <div className="flex flex-wrap gap-1.5">
            {event.args.map((a, i) => (
              <span
                key={`${a.name}-${i}`}
                className="max-w-full truncate rounded-md bg-gray-100 px-1.5 py-0.5 font-mono text-[10px] text-gray-700 dark:bg-gray-800 dark:text-gray-200"
                title={`${a.name}=${a.value}`}
              >
                {a.name}=<span className="font-semibold">{a.value}</span>
              </span>
            ))}
          </div>
        </div>
      )}
      {detectionRows.length > 0 && (
        <div>
          <h5 className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-gray-400 dark:text-gray-500">
            Detector model scores
          </h5>
          <KeyValues rows={detectionRows} />
        </div>
      )}
      {event.risk_factors && Object.keys(event.risk_factors).length > 0 && (
        <div>
          <h5 className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-gray-400 dark:text-gray-500">
            Risk score factors (total {event.risk_score}/100)
          </h5>
          <FactorBars factors={event.risk_factors} />
        </div>
      )}
      {event.ioc_matches && event.ioc_matches.length > 0 && (
        <div>
          <h5 className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-red-500 dark:text-red-400">
            Threat intelligence (IOC) matches
          </h5>
          <pre className="scrollbar-thin overflow-x-auto rounded-lg bg-red-50/70 p-2 font-mono text-[10px] leading-relaxed text-red-800 dark:bg-red-500/10 dark:text-red-200">
            {JSON.stringify(event.ioc_matches, null, 2)}
          </pre>
        </div>
      )}
      {event.triage_summary && (
        <div>
          <h5 className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-gray-400 dark:text-gray-500">
            AI triage summary{event.triage_verdict ? ` · ${event.triage_verdict}` : ""}
          </h5>
          {event.triage?.what_happened && (
            <p className="mb-1 text-[10px] text-gray-500 dark:text-gray-400">{event.triage.what_happened}</p>
          )}
          <p className="rounded-lg border border-gray-100 bg-gray-50/80 px-2.5 py-2 text-[11px] leading-relaxed text-gray-600 dark:border-gray-800 dark:bg-gray-900/60 dark:text-gray-300">
            {event.triage_summary}
          </p>
          {event.triage_next_steps && event.triage_next_steps.length > 0 && (
            <ol className="mt-1 list-decimal space-y-0.5 pl-4 text-[10px] text-gray-500 dark:text-gray-400">
              {event.triage_next_steps.map((s, i) => (
                <li key={i}>{s}</li>
              ))}
            </ol>
          )}
        </div>
      )}
    </div>
  );
}

function AlertDetails({ alert }: { alert: AlertRecord }) {
  const modelScores = Object.entries(alert.model_scores || {})
    .filter(([, v]) => typeof v === "number")
    .map(([k, v]) => ({ label: k, value: formatScore(Number(v)) }));
  return (
    <div className="space-y-4">
      <KeyValues
        rows={[
          { label: "Alert ID", value: alert.alert_id },
          { label: "Timestamp", value: formatDateTime(alert.timestamp) },
          { label: "Host", value: alert.host },
          { label: "Source IP", value: alert.source_ip },
          { label: "Process", value: alert.process_name },
          { label: "PID", value: String(alert.pid) },
          { label: "User ID", value: String(alert.user_id) },
          { label: "Syscall", value: alert.event_name },
          { label: "Return value", value: String(alert.return_value) },
          { label: "Ensemble score", value: formatScore(alert.ensemble_score) },
          { label: "Risk score", value: `${alert.risk_score}/100` },
          { label: "Severity", value: alert.severity },
          { label: "Technique", value: `${alert.primary_technique} — ${alert.primary_technique_name}` },
          { label: "Tactic", value: alert.primary_tactic },
          { label: "IOC hit", value: alert.ioc_hit ? "Yes" : "No" },
          { label: "Playbook", value: `${alert.playbook?.playbook_id || "-"} (${alert.playbook?.state || "-"})` },
          { label: "Detect time", value: alert.detect_ms !== undefined ? `${alert.detect_ms} ms` : "-" },
          { label: "Respond time", value: alert.respond_ms !== undefined ? `${alert.respond_ms} ms` : "-" },
        ]}
      />
      {alert.args && alert.args.length > 0 && (
        <div>
          <h5 className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-gray-400 dark:text-gray-500">
            Syscall arguments
          </h5>
          <div className="flex flex-wrap gap-1.5">
            {alert.args.map((a, i) => (
              <span
                key={`${a.name}-${i}`}
                className="max-w-full truncate rounded-md bg-gray-100 px-1.5 py-0.5 font-mono text-[10px] text-gray-700 dark:bg-gray-800 dark:text-gray-200"
                title={`${a.name}=${a.value}`}
              >
                {a.name}=<span className="font-semibold">{a.value}</span>
              </span>
            ))}
          </div>
        </div>
      )}
      {modelScores.length > 0 && (
        <div>
          <h5 className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-gray-400 dark:text-gray-500">
            Detector model scores
          </h5>
          <KeyValues rows={modelScores} />
        </div>
      )}
      {alert.risk_factors && Object.keys(alert.risk_factors).length > 0 && (
        <div>
          <h5 className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-gray-400 dark:text-gray-500">
            Risk score factors (total {alert.risk_score}/100)
          </h5>
          <FactorBars factors={alert.risk_factors} />
        </div>
      )}
      {alert.mitre_techniques && alert.mitre_techniques.length > 0 && (
        <div>
          <h5 className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-gray-400 dark:text-gray-500">
            MITRE ATT&CK techniques
          </h5>
          <div className="flex flex-wrap gap-1.5">
            {alert.mitre_techniques.map((t) => (
              <span
                key={t.id}
                className="rounded-md bg-indigo-50 px-1.5 py-0.5 text-[10px] font-medium text-indigo-700 dark:bg-indigo-500/10 dark:text-indigo-300"
                title={`${t.name} (${t.tactic})`}
              >
                {t.id} — {t.name}
              </span>
            ))}
          </div>
        </div>
      )}
      {alert.triage && (
        <div className="space-y-2">
          <h5 className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-gray-400 dark:text-gray-500">
            AI triage ({alert.triage.engine}{alert.triage.used_llm ? " · LLM" : " · offline fallback"})
          </h5>
          {alert.triage.verdict && (
            <div className="flex flex-wrap gap-1.5 text-[10px]">
              <span className="rounded-md bg-indigo-50 px-1.5 py-0.5 font-semibold text-indigo-700 dark:bg-indigo-500/10 dark:text-indigo-300">
                Verdict: {alert.triage.verdict}
              </span>
              {alert.triage.severity && (
                <span className="rounded-md bg-amber-50 px-1.5 py-0.5 font-semibold text-amber-700 dark:bg-amber-500/10 dark:text-amber-300">
                  Severity: {alert.triage.severity}
                </span>
              )}
              {alert.triage.alert_time && (
                <span className="rounded-md bg-gray-100 px-1.5 py-0.5 font-mono text-gray-600 dark:bg-gray-800 dark:text-gray-300">
                  {alert.triage.alert_time}
                </span>
              )}
            </div>
          )}
          {alert.triage.what_happened && (
            <p className="text-[10px] leading-relaxed text-gray-500 dark:text-gray-400">
              <span className="font-semibold uppercase tracking-wider">What happened: </span>
              {alert.triage.what_happened}
            </p>
          )}
          {alert.triage.affected && (
            <p className="text-[10px] leading-relaxed text-gray-500 dark:text-gray-400">
              <span className="font-semibold uppercase tracking-wider">Affected: </span>
              host {alert.triage.affected.host} · user {alert.triage.affected.user_id} · process {alert.triage.affected.process} (PID {alert.triage.affected.pid}) · source IP {alert.triage.affected.source_ip}
            </p>
          )}
          {alert.triage.evidence && (
            <p className="text-[10px] leading-relaxed text-gray-500 dark:text-gray-400">
              <span className="font-semibold uppercase tracking-wider">Evidence: </span>
              syscall {alert.triage.evidence.syscall} (return {alert.triage.evidence.return_value})
              {alert.triage.evidence.args && alert.triage.evidence.args.length > 0 ? ` · args ${alert.triage.evidence.args.join(", ")}` : ""}
              {alert.triage.evidence.ioc_hit ? ` · ${alert.triage.evidence.ioc_matches?.length ?? 0} IOC match(es)` : " · no IOC match"}
              {alert.triage.evidence.file_hashes && alert.triage.evidence.file_hashes.length > 0 ? ` · hashes ${alert.triage.evidence.file_hashes.join(", ")}` : ""}
            </p>
          )}
          {alert.triage.attack && (
            <p className="text-[10px] leading-relaxed text-gray-500 dark:text-gray-400">
              <span className="font-semibold uppercase tracking-wider">ATT&amp;CK mapping: </span>
              {alert.triage.attack.tactic} / {alert.triage.attack.technique_id} ({alert.triage.attack.technique_name})
            </p>
          )}
          <p className="rounded-lg border border-gray-100 bg-gray-50/80 px-2.5 py-2 text-[11px] leading-relaxed text-gray-600 dark:border-gray-800 dark:bg-gray-900/60 dark:text-gray-300">
            {alert.triage.summary}
          </p>
          {alert.triage.next_steps && alert.triage.next_steps.length > 0 && (
            <div>
              <h5 className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-gray-400 dark:text-gray-500">
                Next steps
              </h5>
              <ol className="list-decimal space-y-0.5 pl-4 text-[10px] text-gray-600 dark:text-gray-300">
                {alert.triage.next_steps.map((s, i) => (
                  <li key={i}>{s}</li>
                ))}
              </ol>
            </div>
          )}
        </div>
      )}
      {alert.playbook?.steps && alert.playbook.steps.length > 0 && (
        <div>
          <h5 className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-gray-400 dark:text-gray-500">
            Playbook execution
          </h5>
          <ul className="space-y-1">
            {alert.playbook.steps.map((s, i) => (
              <li
                key={`${s.action}-${i}`}
                className="flex items-start justify-between gap-2 rounded-md border border-gray-100 bg-gray-50/80 px-2 py-1.5 text-[10px] dark:border-gray-800 dark:bg-gray-900/60"
              >
                <div className="min-w-0">
                  <div className="font-mono font-medium text-gray-700 dark:text-gray-200">{s.action}</div>
                  {s.message && <div className="text-gray-500 dark:text-gray-400">{s.message}</div>}
                </div>
                <Badge variant={s.status === "ok" || s.status === "completed" ? "success" : s.status === "pending_approval" ? "warning" : "neutral"}>
                  {s.status}
                </Badge>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

export default function RecentTable({
  events,
  alerts,
}: {
  events: SystemEvent[];
  alerts: AlertRecord[];
}) {
  const [mode, setMode] = useState<Mode>("events");
  const [query, setQuery] = useState("");
  const [severity, setSeverity] = useState<Severity | "ALL">("ALL");
  const [openId, setOpenId] = useState<string | null>(null);

  const q = query.trim().toLowerCase();

  const filteredEvents = useMemo(() => {
    const sorted = [...events].sort((a, b) => (b.ts || 0) - (a.ts || 0));
    return sorted.filter((e) => {
      if (severity !== "ALL" && e.severity !== severity) return false;
      if (!q) return true;
      return [
        e.host,
        e.source_ip,
        e.process,
        e.event_name,
        e.path || "",
        e.addr || "",
        e.technique,
        e.technique_name,
        e.alert_id || "",
      ]
        .join(" ")
        .toLowerCase()
        .includes(q);
    });
  }, [events, severity, q]);

  const filteredAlerts = useMemo(() => {
    const sorted = [...alerts].sort((a, b) => (b.timestamp || 0) - (a.timestamp || 0));
    return sorted.filter((a) => {
      if (severity !== "ALL" && a.severity !== severity) return false;
      if (!q) return true;
      return [
        a.alert_id,
        a.host,
        a.source_ip,
        a.process_name,
        a.event_name,
        a.primary_technique,
        a.primary_technique_name,
        a.primary_tactic,
        a.triage?.summary || "",
      ]
        .join(" ")
        .toLowerCase()
        .includes(q);
    });
  }, [alerts, severity, q]);

  const shown = mode === "events" ? filteredEvents : filteredAlerts;
  const total = mode === "events" ? events.length : alerts.length;

  return (
    <section className="card-surface overflow-hidden">
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-200/70 p-5 dark:border-white/10 sm:p-6">
        <div>
          <h2 className="flex items-center gap-2.5 text-base font-semibold text-gray-900 dark:text-gray-50">
            <span className="gradient-bar inline-block h-5 w-1.5 rounded-full" />
            Recent Analyzed Data
          </h2>
          <p className="mt-1.5 text-[11px] leading-relaxed text-gray-500 dark:text-gray-400">
            Inspect each event or alert yourself. Click a row to open its full details.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2.5">
          <div className="inline-flex rounded-lg border border-gray-200 bg-gray-50 p-0.5 text-[11px] dark:border-gray-800 dark:bg-gray-900">
            {(
              [
                { id: "events", label: `Events (${events.length})` },
                { id: "alerts", label: `Alerts (${alerts.length})` },
              ] as Array<{ id: Mode; label: string }>
            ).map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => {
                  setMode(m.id);
                  setOpenId(null);
                }}
                className={cx(
                  "rounded-md px-2.5 py-1 font-semibold transition-colors",
                  mode === m.id
                    ? "bg-white text-indigo-700 shadow-sm dark:bg-gray-800 dark:text-indigo-300"
                    : "text-gray-500 hover:text-gray-800 dark:text-gray-400 dark:hover:text-gray-200",
                )}
              >
                {m.label}
              </button>
            ))}
          </div>
          <div className="relative">
            <Search className="pointer-events-none absolute left-2.5 top-1/2 size-3.5 -translate-y-1/2 text-gray-400" />
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search host, IP, process, MITRE…"
              aria-label="Search recent data"
              className="w-64 rounded-xl border border-slate-200 bg-white/90 py-2 pl-8 pr-3 text-[11px] text-gray-800 placeholder:text-gray-400 dark:border-white/10 dark:bg-gray-950/80 dark:text-gray-100"
            />
          </div>
          <select
            value={severity}
            onChange={(e) => setSeverity(e.target.value as Severity | "ALL")}
            aria-label="Filter by severity"
            className="rounded-xl border border-slate-200 bg-white/90 px-3 py-2 text-[11px] text-gray-700 dark:border-white/10 dark:bg-gray-950/80 dark:text-gray-200"
          >
            <option value="ALL">All severities ({total})</option>
            {SEVERITY_ORDER.map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </select>
        </div>
      </div>

      {!shown.length ? (
        <div className="flex h-56 flex-col items-center justify-center gap-1.5 px-4 text-center text-xs text-gray-500 dark:text-gray-400">
          <p>
            {total === 0
              ? "No data yet. Start a simulation above to fill the table step by step."
              : "No rows match your filters."}
          </p>
        </div>
      ) : (
        <div className="scrollbar-thin max-h-[560px] overflow-auto">
          <table className="w-full border-collapse text-left text-[11px] [&_td]:py-2.5 [&_th]:py-2.5">
            <thead className="sticky top-0 z-10 bg-white/90 text-[10px] uppercase tracking-wider text-gray-500 backdrop-blur-md dark:bg-gray-900/90 dark:text-gray-400">
              <tr>
                <th className="w-6 px-3 py-2" />
                <th className="px-2 py-2 font-semibold">Time</th>
                <th className="px-2 py-2 font-semibold">Severity</th>
                <th className="px-2 py-2 font-semibold">Risk</th>
                {mode === "events" ? (
                  <>
                    <th className="px-2 py-2 font-semibold">Syscall / Process</th>
                    <th className="px-2 py-2 font-semibold">Host</th>
                    <th className="px-2 py-2 font-semibold">Source IP</th>
                    <th className="px-2 py-2 font-semibold">MITRE technique</th>
                    <th className="px-2 py-2 font-semibold">Verdict</th>
                  </>
                ) : (
                  <>
                    <th className="px-2 py-2 font-semibold">Alert ID</th>
                    <th className="px-2 py-2 font-semibold">Event / Process</th>
                    <th className="px-2 py-2 font-semibold">Host / IP</th>
                    <th className="px-2 py-2 font-semibold">MITRE</th>
                    <th className="px-2 py-2 font-semibold">Playbook</th>
                  </>
                )}
              </tr>
            </thead>
            <tbody>
              {mode === "events"
                ? filteredEvents.map((e, idx) => {
                    const key = `${e.id || e.alert_id || e.ts}-${idx}`;
                    const open = openId === key;
                    return (
                      <FragmentRow
                        key={key}
                        open={open}
                        onToggle={() => setOpenId(open ? null : key)}
                        cells={
                          <>
                            <td className="px-2 py-2 font-mono text-gray-600 dark:text-gray-300">
                              {formatTime(e.ts)}
                            </td>
                            <td className="px-2 py-2">
                              <Badge variant={e.alerted ? severityTone(e.severity) : "success"}>
                                {e.alerted ? e.severity : "Clean"}
                              </Badge>
                            </td>
                            <td className="px-2 py-2 font-mono text-gray-700 dark:text-gray-200">
                              {e.risk_score}/100
                              <span className="ml-1 text-gray-400">({formatScore(e.score)})</span>
                            </td>
                            <td className="px-2 py-2">
                              <span className="font-mono font-medium text-gray-800 dark:text-gray-100">
                                {e.event_name}
                              </span>
                              <span className="text-gray-500 dark:text-gray-400"> · {e.process}</span>
                              {e.path && (
                                <div className="max-w-[220px] truncate text-gray-400 dark:text-gray-500" title={e.path}>
                                  {e.path}
                                </div>
                              )}
                              {!e.path && e.addr && (
                                <div className="text-gray-400 dark:text-gray-500">
                                  {e.addr}
                                  {e.port ? `:${e.port}` : ""}
                                </div>
                              )}
                            </td>
                            <td className="px-2 py-2 text-gray-600 dark:text-gray-300">{e.host}</td>
                            <td className="px-2 py-2 font-mono text-gray-600 dark:text-gray-300">{e.source_ip}</td>
                            <td className="px-2 py-2">
                              <div className="font-mono text-gray-700 dark:text-gray-200">{e.technique}</div>
                              <div className="max-w-[200px] truncate text-gray-400 dark:text-gray-500" title={e.technique_name}>
                                {e.technique_name}
                              </div>
                            </td>
                            <td className="px-2 py-2">
                              <Badge variant={e.alerted ? "error" : "success"}>
                                {e.alerted ? "Alert raised" : "Clean"}
                              </Badge>
                              {e.playbook_state && (
                                <div className="mt-0.5 text-[10px] text-gray-400 dark:text-gray-500">
                                  {e.playbook_state}
                                </div>
                              )}
                            </td>
                          </>
                        }
                        details={<EventDetails event={e} />}
                      />
                    );
                  })
                : filteredAlerts.map((a, idx) => {
                    const key = `${a.alert_id}-${idx}`;
                    const open = openId === key;
                    return (
                      <FragmentRow
                        key={key}
                        open={open}
                        onToggle={() => setOpenId(open ? null : key)}
                        cells={
                          <>
                            <td className="px-2 py-2 font-mono text-gray-600 dark:text-gray-300">
                              {formatTime(a.timestamp)}
                            </td>
                            <td className="px-2 py-2">
                              <Badge variant={severityTone(a.severity)}>{a.severity}</Badge>
                            </td>
                            <td className="px-2 py-2 font-mono text-gray-700 dark:text-gray-200">
                              {a.risk_score}/100
                              <span className="ml-1 text-gray-400">({formatScore(a.ensemble_score)})</span>
                            </td>
                            <td className="px-2 py-2 font-mono text-gray-600 dark:text-gray-300">{a.alert_id}</td>
                            <td className="px-2 py-2">
                              <span className="font-mono font-medium text-gray-800 dark:text-gray-100">
                                {a.event_name}
                              </span>
                              <span className="text-gray-500 dark:text-gray-400"> · {a.process_name}</span>
                              {a.args && a.args.length > 0 && (
                                <div className="max-w-[220px] truncate text-gray-400 dark:text-gray-500">
                                  {a.args.map((x) => `${x.name}=${x.value}`).join(" ")}
                                </div>
                              )}
                            </td>
                            <td className="px-2 py-2">
                              <div className="text-gray-600 dark:text-gray-300">{a.host}</div>
                              <div className="font-mono text-gray-400 dark:text-gray-500">{a.source_ip}</div>
                            </td>
                            <td className="px-2 py-2">
                              <div className="font-mono text-gray-700 dark:text-gray-200">{a.primary_technique}</div>
                              <div className="max-w-[200px] truncate text-gray-400 dark:text-gray-500" title={a.primary_technique_name}>
                                {a.primary_technique_name}
                              </div>
                            </td>
                            <td className="px-2 py-2">
                              <div className="font-mono text-gray-700 dark:text-gray-200">
                                {a.playbook?.playbook_id || "-"}
                              </div>
                              <div className="text-gray-400 dark:text-gray-500">{a.playbook?.state || "-"}</div>
                            </td>
                          </>
                        }
                        details={<AlertDetails alert={a} />}
                      />
                    );
                  })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

function FragmentRow({
  open,
  onToggle,
  cells,
  details,
}: {
  open: boolean;
  onToggle: () => void;
  cells: React.ReactNode;
  details: React.ReactNode;
}) {
  return (
    <>
      <tr
        onClick={onToggle}
        className={cx(
          "cursor-pointer border-b border-gray-100 transition-colors hover:bg-gray-50/80 dark:border-gray-800/80 dark:hover:bg-gray-900/60",
          open && "bg-indigo-50/40 dark:bg-indigo-500/5",
        )}
      >
        <td className="px-3 py-2 text-gray-400">
          {open ? <ChevronDown className="size-3.5" /> : <ChevronRight className="size-3.5" />}
        </td>
        {cells}
      </tr>
      {open && (
        <tr className="border-b border-gray-100 bg-indigo-50/30 dark:border-gray-800/80 dark:bg-indigo-500/[0.04]">
          <td colSpan={9} className="px-6 py-4">
            {details}
          </td>
        </tr>
      )}
    </>
  );
}
