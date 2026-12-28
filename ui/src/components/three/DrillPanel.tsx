"use client";

import {
  Activity,
  AlertTriangle,
  AppWindow,
  ArrowLeft,
  CheckCircle2,
  FileText,
  Globe,
  Network,
  Server,
  ShieldCheck,
  X,
} from "lucide-react";
import type { ReactNode } from "react";
import { useMemo } from "react";

import {
  BarList,
  ChipList,
  ColumnChart,
  GaugeRow,
  KeyValueGrid,
  SectionTitle,
} from "@/components/charts/MiniCharts";
import { MitreIdButton } from "@/components/mitre/MitreContext";
import { Badge } from "@/components/ui/Badge";
import type {
  AiSoarInfo,
  AppInfo,
  CategoryInfo,
  ExternalIpInfo,
  FileInfo,
  LinkInfo,
  SystemEvent,
  SystemUsage,
  SystemView,
} from "@/lib/api";
import {
  formatDateTime,
  formatNumber,
  formatPercent,
  formatTime,
  formatUptime,
  SEVERITY_ORDER,
  severityTone,
} from "@/lib/format";
import { buildEventBuckets, isNetworkEvent } from "@/lib/series";
import { cx } from "@/lib/utils";
import { useSceneStore } from "@/store/useSceneStore";

const NETWORK_NAMES = new Set(["connect", "socket", "bind", "listen", "accept", "accept4"]);

function Banner({ ok, children }: { ok: boolean; children: ReactNode }) {
  return (
    <div
      className={cx(
        "flex items-start gap-2 rounded-lg border px-2.5 py-2 text-[11px] font-medium leading-snug",
        ok
          ? "border-emerald-200 bg-emerald-50 text-emerald-700 dark:border-emerald-500/30 dark:bg-emerald-500/10 dark:text-emerald-300"
          : "border-red-200 bg-red-50 text-red-700 dark:border-red-500/30 dark:bg-red-500/10 dark:text-red-300",
      )}
    >
      {ok ? (
        <CheckCircle2 className="mt-0.5 size-3.5 shrink-0" />
      ) : (
        <AlertTriangle className="mt-0.5 size-3.5 shrink-0" />
      )}
      <span>{children}</span>
    </div>
  );
}

function PanelShell({
  icon,
  color,
  title,
  subtitle,
  onClose,
  children,
}: {
  icon: ReactNode;
  color: string;
  title: string;
  subtitle?: string;
  onClose: () => void;
  children: ReactNode;
}) {
  return (
    <aside className="pointer-events-auto absolute right-4 top-16 z-30 flex max-h-[calc(100%-5rem)] w-[min(400px,calc(100%-2rem))] flex-col overflow-hidden rounded-2xl border border-indigo-200/70 bg-gradient-to-b from-white/95 via-white/95 to-indigo-50/90 shadow-[0_24px_60px_-16px_rgba(79,70,229,0.5)] backdrop-blur-md dark:border-indigo-400/25 dark:from-gray-950/95 dark:via-gray-950/95 dark:to-indigo-950/80">
      <div className="flex items-start gap-2.5 border-b border-slate-200/70 px-4 py-3.5 dark:border-white/10">
        <button
          type="button"
          onClick={onClose}
          className="mt-0.5 inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white/80 px-2 py-1 text-[10px] font-medium text-gray-600 transition-colors hover:bg-white dark:border-white/10 dark:bg-gray-900/70 dark:text-gray-300 dark:hover:bg-gray-800"
          title="Back to full system view"
        >
          <ArrowLeft className="size-3" />
          Back
        </button>
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-2">
            <span
              className="inline-flex size-6 shrink-0 items-center justify-center rounded-lg text-white shadow-sm"
              style={{ backgroundColor: color }}
            >
              {icon}
            </span>
            <h3 className="truncate text-sm font-semibold text-gray-900 dark:text-gray-50">{title}</h3>
          </div>
          {subtitle && (
            <p className="mt-1 truncate text-[10px] text-gray-500 dark:text-gray-400" title={subtitle}>
              {subtitle}
            </p>
          )}
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close drill-down"
          className="rounded-lg p-1.5 text-gray-400 transition-colors hover:bg-white hover:text-gray-700 dark:hover:bg-gray-800 dark:hover:text-gray-200"
        >
          <X className="size-3.5" />
        </button>
      </div>
      <div className="scrollbar-thin flex-1 space-y-4 overflow-y-auto px-4 py-4">{children}</div>
    </aside>
  );
}

function RecentEvents({ events, limit = 6 }: { events: SystemEvent[]; limit?: number }) {
  if (!events.length) {
    return <p className="text-[11px] text-gray-400 dark:text-gray-500">No events for this component.</p>;
  }
  return (
    <ul className="space-y-1">
      {events.slice(0, limit).map((e, i) => (
        <li
          key={`${e.id || e.ts}-${i}`}
          className="flex items-center justify-between gap-2 rounded-md border border-gray-100 bg-gray-50/70 px-2 py-1.5 text-[10px] dark:border-gray-800 dark:bg-gray-900/60"
        >
          <div className="min-w-0">
            <div className="truncate font-medium text-gray-700 dark:text-gray-200">
              {e.event_name} · {e.process}
              {e.path ? ` · ${e.path}` : ""}
              {e.addr ? ` · ${e.addr}` : ""}
            </div>
            <div className="text-gray-400 dark:text-gray-500">
              {formatTime(e.ts)} · {e.host} · score {Number(e.score || 0).toFixed(2)}
            </div>
          </div>
          <Badge variant={e.alerted ? severityTone(e.severity) : "success"} className="shrink-0">
            {e.alerted ? e.severity : "Clean"}
          </Badge>
        </li>
      ))}
    </ul>
  );
}

function SystemDetails({ view }: { view: SystemView }) {
  const sys = view.system;
  const buckets = useMemo(() => buildEventBuckets(view.events), [view.events]);
  return (
    <>
      <Banner ok={sys.harmless}>
        {sys.harmless
          ? "No harmful activity found on this system in the current session."
          : `${sys.alert_count} harmful event(s) found. AI-SOAR is handling the response.`}
      </Banner>
      <div className="space-y-2">
        <SectionTitle>Current system usage</SectionTitle>
        <GaugeRow label="CPU" value={sys.cpu_percent} variant={Number(sys.cpu_percent) > 85 ? "error" : "default"} />
        <GaugeRow
          label="Memory"
          value={sys.memory_percent}
          detail={
            sys.memory_used_gb !== null && sys.memory_total_gb !== null
              ? `${sys.memory_used_gb} / ${sys.memory_total_gb} GB`
              : undefined
          }
          variant={Number(sys.memory_percent) > 85 ? "error" : "default"}
        />
        <GaugeRow
          label="Disk"
          value={sys.disk_percent}
          detail={
            sys.disk_used_gb !== null && sys.disk_total_gb !== null
              ? `${sys.disk_used_gb} / ${sys.disk_total_gb} GB`
              : undefined
          }
          variant={Number(sys.disk_percent) > 85 ? "error" : "default"}
        />
        {sys.usage_source !== "psutil" && (
          <p className="text-[10px] text-amber-600 dark:text-amber-400">
            Live usage is not available. Install psutil to show real CPU, memory and disk usage.
          </p>
        )}
      </div>
      <KeyValueGrid
        rows={[
          { label: "Hostname", value: sys.hostname },
          { label: "OS", value: sys.os },
          { label: "Uptime", value: formatUptime(sys.uptime_seconds) },
          { label: "OS processes", value: formatNumber(sys.process_count) },
          { label: "Monitored hosts", value: sys.monitored_hosts.join(", ") || "-" },
          { label: "Apps seen", value: String(sys.app_count) },
          { label: "Events analyzed", value: String(sys.event_count) },
          { label: "Alerts", value: String(sys.alert_count) },
        ]}
      />
      <div className="space-y-1.5">
        <SectionTitle>Activity by category</SectionTitle>
        <BarList
          data={view.categories.map((c) => ({
            label: c.label,
            value: c.count,
            color: c.harmless ? "#10b981" : "#ef4444",
            hint: `${c.label}: ${c.count} item(s), ${c.alert_count} harmful`,
          }))}
        />
      </div>
      <div className="space-y-1.5">
        <SectionTitle>Analyzed events over time</SectionTitle>
        <ColumnChart
          data={buckets.map((b) => ({
            label: b.label,
            value: b.events,
            secondary: b.alerts,
            hint: `${b.label}: ${b.events} event(s), ${b.alerts} alert(s)`,
          }))}
          showLegend
        />
      </div>
    </>
  );
}

function AiDetails({ view }: { view: SystemView }) {
  const ai: AiSoarInfo = view.ai_soar;
  const buckets = useMemo(() => buildEventBuckets(view.events), [view.events]);
  return (
    <>
      <Banner ok={ai.harmful_events === 0}>{ai.verdict}</Banner>
      <KeyValueGrid
        rows={[
          { label: "Events analyzed", value: String(ai.events_analyzed) },
          { label: "Harmful events", value: String(ai.harmful_events) },
          { label: "Alerts raised", value: String(ai.alerts_total) },
          { label: "Pending approvals", value: String(ai.pending_approvals) },
          { label: "Blocked IPs", value: String(ai.blocked_ips) },
          { label: "Tickets", value: String(ai.tickets) },
          {
            label: "Detector",
            value: ai.detector_model_active
              ? `${ai.detector_engine} (model active)`
              : `${ai.detector_engine} (heuristic fallback)`,
          },
          { label: "LLM triage", value: ai.llm_backend },
          { label: "Mode", value: ai.dry_run ? "DRY_RUN" : "ENFORCE" },
          { label: "Playbooks loaded", value: String(ai.playbooks_loaded) },
        ]}
      />
      <div className="space-y-1.5">
        <SectionTitle>AI-SOAR analysis by category</SectionTitle>
        <BarList
          data={view.categories.map((c) => ({
            label: c.label,
            value: c.count,
            color: c.harmless ? "#10b981" : "#ef4444",
            hint: c.description,
          }))}
        />
      </div>
      <div className="space-y-1.5">
        <SectionTitle>Top MITRE techniques seen</SectionTitle>
        {Object.entries(ai.top_techniques || {}).length ? (
          <div className="space-y-1.5">
            {Object.entries(ai.top_techniques || {}).map(([k, v]) => (
              <div key={k} className="flex items-center justify-between gap-2">
                <MitreIdButton id={k} />
                <span className="shrink-0 font-mono text-[10px] font-semibold text-gray-600 dark:text-gray-300">
                  {Number(v)}
                </span>
              </div>
            ))}
          </div>
        ) : (
          <span className="text-[11px] text-gray-400 dark:text-gray-500">No techniques mapped yet.</span>
        )}
      </div>
      <div className="space-y-1.5">
        <SectionTitle>Events analyzed over time</SectionTitle>
        <ColumnChart
          data={buckets.map((b) => ({
            label: b.label,
            value: b.events,
            secondary: b.alerts,
            hint: `${b.label}: ${b.events} event(s), ${b.alerts} alert(s)`,
          }))}
          showLegend
        />
      </div>
    </>
  );
}

function CategoryDetails({ view, category }: { view: SystemView; category: CategoryInfo }) {
  const isNetwork = category.key === "network";
  const isFiles = category.key === "files";
  const events = useMemo(() => {
    if (isNetwork) {
      return view.events.filter(
        (e) =>
          NETWORK_NAMES.has(e.event_name) ||
          (e.addr && !e.addr.startsWith("10.") && !e.addr.startsWith("192.168.") && e.addr.includes(".")),
      );
    }
    if (isFiles) return view.events.filter((e) => Boolean(e.path));
    return view.events;
  }, [view.events, isNetwork, isFiles]);

  const buckets = useMemo(() => buildEventBuckets(events), [events]);
  const bars = isNetwork
    ? view.external_ips.map((ip) => ({
        label: ip.ip,
        value: ip.event_count,
        color: ip.harmless ? "#06b6d4" : "#ef4444",
        hint: `External IP ${ip.ip}: apps ${ip.apps.join(", ")}`,
      }))
    : isFiles
      ? view.files.map((f) => ({
          label: f.path,
          value: f.event_count,
          color: f.harmless ? "#f59e0b" : "#ef4444",
          hint: `${f.path}: apps ${f.apps.join(", ")}`,
        }))
      : view.applications.map((a) => ({
          label: a.name,
          value: a.event_count,
          color: a.harmless ? "#3b82f6" : "#ef4444",
          hint: `${a.name}: ${a.event_count} event(s)`,
        }));

  return (
    <>
      <Banner ok={category.harmless}>
        {category.harmless
          ? `AI-SOAR inspected ${category.count} item(s) in ${category.label} and found no harmful activity.`
          : `${category.alert_count} harmful event(s) detected in ${category.label}. Response playbooks are running.`}
      </Banner>
      <p className="text-[11px] leading-relaxed text-gray-600 dark:text-gray-300">{category.description}</p>
      <KeyValueGrid
        rows={[
          { label: "Items seen", value: String(category.count) },
          { label: "Harmful events", value: String(category.alert_count) },
          { label: "Verdict", value: category.harmless ? "Clean" : "Threat handled" },
          { label: "Checked by", value: "AI-SOAR hybrid detector" },
        ]}
      />
      <div className="space-y-1.5">
        <SectionTitle>{isNetwork ? "External IP traffic" : isFiles ? "Files touched" : "Applications monitored"}</SectionTitle>
        <BarList data={bars} emptyText="No items in this category yet." />
      </div>
      <div className="space-y-1.5">
        <SectionTitle>Category events over time</SectionTitle>
        <ColumnChart
          data={buckets.map((b) => ({
            label: b.label,
            value: b.events,
            secondary: b.alerts,
            hint: `${b.label}: ${b.events} event(s), ${b.alerts} harmful`,
          }))}
          showLegend
        />
      </div>
      <div className="space-y-1.5">
        <SectionTitle>Recent events</SectionTitle>
        <RecentEvents events={events} />
      </div>
    </>
  );
}

function AppDetails({ view, app }: { view: SystemView; app: AppInfo }) {
  const events = useMemo(
    () => view.events.filter((e) => e.process === app.name),
    [view.events, app.name],
  );
  const buckets = useMemo(() => buildEventBuckets(events), [events]);
  const opsBars = Object.entries(app.events_by_name)
    .sort((a, b) => b[1] - a[1])
    .map(([k, v]) => ({ label: k, value: v, color: app.harmless ? "#10b981" : "#ef4444" }));
  const totalEvents = Math.max(1, view.system.event_count);
  const share = Math.min(100, (app.event_count / totalEvents) * 100);
  return (
    <>
      <Banner ok={app.harmless}>
        {app.harmless
          ? `${app.name} looks clean. AI-SOAR found no harmful behavior for this application.`
          : `${app.name} has ${app.alert_count} harmful event(s) with severity ${app.max_severity ?? "-"}.`}
      </Banner>
      <KeyValueGrid
        rows={[
          { label: "Events", value: String(app.event_count) },
          { label: "Alerts", value: String(app.alert_count) },
          { label: "Max risk", value: `${app.max_risk}/100` },
          { label: "Max AI score", value: Number(app.max_score || 0).toFixed(2) },
          { label: "Hosts", value: app.hosts.join(", ") || "-" },
          { label: "PIDs", value: app.pids.join(", ") || "-" },
          { label: "Users", value: app.user_ids.join(", ") || "-" },
          { label: "Last seen", value: formatTime(app.last_seen) },
        ]}
      />
      <div className="space-y-2">
        <SectionTitle>Share of analyzed events</SectionTitle>
        <GaugeRow label={`${app.name} share`} value={share} variant={app.harmless ? "success" : "error"} />
      </div>
      <div className="space-y-1.5">
        <SectionTitle>How it uses the system (syscalls)</SectionTitle>
        <BarList data={opsBars} />
      </div>
      <div className="space-y-1.5">
        <SectionTitle>Events over time</SectionTitle>
        <ColumnChart
          data={buckets.map((b) => ({
            label: b.label,
            value: b.events,
            secondary: b.alerts,
            hint: `${b.label}: ${b.events} event(s), ${b.alerts} alert(s)`,
          }))}
          showLegend
        />
      </div>
      <div className="space-y-1.5">
        <SectionTitle>Files touched</SectionTitle>
        <ChipList items={app.files} emptyText="No files touched." />
      </div>
      <div className="space-y-1.5">
        <SectionTitle>External IP connections</SectionTitle>
        <ChipList items={app.ips} emptyText="No external IP connections." tone={app.harmless ? "info" : "danger"} />
      </div>
      {app.techniques.length > 0 && (
        <div className="space-y-1.5">
          <SectionTitle>MITRE techniques</SectionTitle>
          <div className="flex flex-col items-start gap-1.5">
            {app.techniques.map((tid) => (
              <MitreIdButton key={tid} id={tid} />
            ))}
          </div>
        </div>
      )}
      {app.triage_summaries.length > 0 && (
        <div className="space-y-1.5">
          <SectionTitle>AI triage</SectionTitle>
          <p className="rounded-lg border border-gray-100 bg-gray-50/70 px-2.5 py-2 text-[11px] leading-relaxed text-gray-600 dark:border-gray-800 dark:bg-gray-900/60 dark:text-gray-300">
            {app.triage_summaries[0]}
          </p>
        </div>
      )}
      <div className="space-y-1.5">
        <SectionTitle>Recent events</SectionTitle>
        <RecentEvents events={events} />
      </div>
    </>
  );
}

function IpDetails({ view, ip }: { view: SystemView; ip: ExternalIpInfo }) {
  const events = useMemo(
    () =>
      view.events.filter(
        (e) => e.source_ip === ip.ip || e.addr === ip.ip || (e.path && e.path.includes(ip.ip)),
      ),
    [view.events, ip.ip],
  );
  const buckets = useMemo(() => buildEventBuckets(events), [events]);
  const opsBars = Object.entries(ip.events_by_name).map(([k, v]) => ({
    label: k,
    value: v,
    color: ip.harmless ? "#64748b" : "#ef4444",
  }));
  return (
    <>
      <Banner ok={ip.harmless}>
        {ip.harmless
          ? `${ip.ip} has clean traffic only. AI-SOAR found no harmful behavior.`
          : `${ip.ip} is linked to ${ip.alert_count} harmful event(s).`}
      </Banner>
      <KeyValueGrid
        rows={[
          { label: "IP address", value: ip.ip },
          { label: "Direction", value: ip.directions.join(", ") || "-" },
          { label: "IOC match", value: ip.is_ioc ? "Yes (threat intel)" : "No" },
          { label: "Ports", value: ip.ports.join(", ") || "-" },
          { label: "Events", value: String(ip.event_count) },
          { label: "Alerts", value: String(ip.alert_count) },
          { label: "Max severity", value: ip.max_severity ?? "-" },
          { label: "Last seen", value: formatTime(ip.last_seen) },
        ]}
      />
      <div className="space-y-1.5">
        <SectionTitle>Applications that use this IP</SectionTitle>
        <ChipList items={ip.apps} tone={ip.harmless ? "info" : "danger"} />
      </div>
      <div className="space-y-1.5">
        <SectionTitle>Hosts involved</SectionTitle>
        <ChipList items={ip.hosts} />
      </div>
      <div className="space-y-1.5">
        <SectionTitle>Connection events</SectionTitle>
        <BarList data={opsBars} />
      </div>
      <div className="space-y-1.5">
        <SectionTitle>Events over time</SectionTitle>
        <ColumnChart
          data={buckets.map((b) => ({
            label: b.label,
            value: b.events,
            secondary: b.alerts,
            hint: `${b.label}: ${b.events} event(s), ${b.alerts} alert(s)`,
          }))}
          showLegend
        />
      </div>
      <div className="space-y-1.5">
        <SectionTitle>Recent events</SectionTitle>
        <RecentEvents events={events} />
      </div>
    </>
  );
}

function FileDetails({ view, file }: { view: SystemView; file: FileInfo }) {
  const events = useMemo(() => view.events.filter((e) => e.path === file.path), [view.events, file.path]);
  const buckets = useMemo(() => buildEventBuckets(events), [events]);
  const opsBars = Object.entries(file.events_by_name).map(([k, v]) => ({
    label: k,
    value: v,
    color: file.harmless ? "#f59e0b" : "#ef4444",
  }));
  return (
    <>
      <Banner ok={file.harmless}>
        {file.harmless
          ? `${file.path} has clean file activity.`
          : `${file.path} is linked to ${file.alert_count} harmful event(s).`}
      </Banner>
      <KeyValueGrid
        rows={[
          { label: "Path", value: file.path },
          { label: "Events", value: String(file.event_count) },
          { label: "Alerts", value: String(file.alert_count) },
          { label: "Max risk", value: `${file.max_risk}/100` },
          { label: "Max severity", value: file.max_severity ?? "-" },
          { label: "Last seen", value: formatTime(file.last_seen) },
        ]}
        columns={1}
      />
      <div className="space-y-1.5">
        <SectionTitle>Applications that touch this file</SectionTitle>
        <ChipList items={file.apps} tone={file.harmless ? "info" : "danger"} />
      </div>
      <div className="space-y-1.5">
        <SectionTitle>Hosts</SectionTitle>
        <ChipList items={file.hosts} />
      </div>
      <div className="space-y-1.5">
        <SectionTitle>File operations</SectionTitle>
        <BarList data={opsBars} />
      </div>
      <div className="space-y-1.5">
        <SectionTitle>Events over time</SectionTitle>
        <ColumnChart
          data={buckets.map((b) => ({
            label: b.label,
            value: b.events,
            secondary: b.alerts,
            hint: `${b.label}: ${b.events} event(s), ${b.alerts} alert(s)`,
          }))}
          showLegend
        />
      </div>
      <div className="space-y-1.5">
        <SectionTitle>Recent events</SectionTitle>
        <RecentEvents events={events} />
      </div>
    </>
  );
}

function LinkDetails({ view, link }: { view: SystemView; link: LinkInfo }) {
  const events = useMemo(() => {
    if (link.kind === "app-system") {
      return view.events.filter((e) => e.process === link.app);
    }
    if (link.kind === "app-ip") {
      return view.events.filter(
        (e) =>
          e.process === link.app && (e.source_ip === link.ip || e.addr === link.ip),
      );
    }
    if (link.kind === "scan") {
      if (link.category === "network") {
        return view.events.filter(
          (e) => NETWORK_NAMES.has(e.event_name) || (e.addr && !e.addr.startsWith("10.")),
        );
      }
      if (link.category === "files") return view.events.filter((e) => Boolean(e.path));
      return view.events;
    }
    return [];
  }, [view.events, link]);

  const buckets = useMemo(() => buildEventBuckets(events), [events]);
  const totalEvents = Math.max(1, view.system.event_count);
  const share = Math.min(100, (link.event_count / totalEvents) * 100);

  if (link.kind === "app-system") {
    const app = view.applications.find((a) => a.name === link.app);
    const opsBars = Object.entries(link.ops || {})
      .sort((a, b) => b[1] - a[1])
      .map(([k, v]) => ({ label: k, value: v, color: link.harmless ? "#10b981" : "#ef4444" }));
    return (
      <>
        <Banner ok={link.harmless}>
          {link.harmless
            ? `${link.app} uses the system with normal operations. No harmful activity found.`
            : `${link.app} has ${link.alert_count} harmful event(s) in how it uses the system.`}
        </Banner>
        <p className="rounded-lg border border-gray-100 bg-gray-50/70 px-2.5 py-2 text-[11px] leading-relaxed text-gray-600 dark:border-gray-800 dark:bg-gray-900/60 dark:text-gray-300">
          {link.description}
        </p>
        <KeyValueGrid
          rows={[
            { label: "Application", value: link.app || "-" },
            { label: "System", value: `${view.system.label} (${(link.hosts || []).join(", ")})` },
            { label: "Events", value: String(link.event_count) },
            { label: "Alerts", value: String(link.alert_count) },
          ]}
        />
        <div className="space-y-2">
          <SectionTitle>Share of system activity</SectionTitle>
          <GaugeRow
            label={`${link.app} share`}
            value={share}
            variant={link.harmless ? "success" : "error"}
          />
        </div>
        <div className="space-y-1.5">
          <SectionTitle>How {link.app} uses the system (syscalls)</SectionTitle>
          <BarList data={opsBars} />
        </div>
        <div className="space-y-1.5">
          <SectionTitle>Files touched by {link.app}</SectionTitle>
          <ChipList items={link.files || []} emptyText="No files touched." />
        </div>
        <div className="space-y-1.5">
          <SectionTitle>External IPs contacted</SectionTitle>
          <ChipList
            items={link.ips || []}
            emptyText="No external IP connections."
            tone={link.harmless ? "info" : "danger"}
          />
        </div>
        {app && app.techniques.length > 0 && (
          <div className="space-y-1.5">
            <SectionTitle>MITRE techniques</SectionTitle>
            <div className="flex flex-col items-start gap-1.5">
              {app.techniques.map((tid) => (
                <MitreIdButton key={tid} id={tid} />
              ))}
            </div>
          </div>
        )}
        <div className="space-y-1.5">
          <SectionTitle>Events over time</SectionTitle>
          <ColumnChart
            data={buckets.map((b) => ({
              label: b.label,
              value: b.events,
              secondary: b.alerts,
              hint: `${b.label}: ${b.events} event(s), ${b.alerts} alert(s)`,
            }))}
            showLegend
          />
        </div>
        <div className="space-y-1.5">
          <SectionTitle>Recent events</SectionTitle>
          <RecentEvents events={events} />
        </div>
      </>
    );
  }

  if (link.kind === "app-ip") {
    const opsBars = Object.entries(
      events.reduce<Record<string, number>>((acc, e) => {
        acc[e.event_name] = (acc[e.event_name] || 0) + 1;
        return acc;
      }, {}),
    ).map(([k, v]) => ({ label: k, value: v, color: link.harmless ? "#94a3b8" : "#ef4444" }));
    return (
      <>
        <Banner ok={link.harmless}>
          {link.harmless
            ? `${link.app} connects to ${link.ip} with clean traffic.`
            : `${link.app} ↔ ${link.ip} has ${link.alert_count} harmful event(s).`}
        </Banner>
        <p className="rounded-lg border border-gray-100 bg-gray-50/70 px-2.5 py-2 text-[11px] leading-relaxed text-gray-600 dark:border-gray-800 dark:bg-gray-900/60 dark:text-gray-300">
          {link.description}
        </p>
        <KeyValueGrid
          rows={[
            { label: "Application", value: link.app || "-" },
            { label: "External IP", value: link.ip || "-" },
            {
              label: "Direction",
              value: (link.directions || []).includes("outbound") ? "App connects out" : "Inbound to app",
            },
            { label: "Ports", value: (link.ports || []).join(", ") || "-" },
            { label: "Events", value: String(link.event_count) },
            { label: "Alerts", value: String(link.alert_count) },
          ]}
        />
        <div className="space-y-1.5">
          <SectionTitle>Connection details</SectionTitle>
          <KeyValueGrid
            rows={[
              { label: "IOC match", value: link.is_ioc ? "Yes (threat intel)" : "No" },
              { label: "Max severity", value: link.max_severity ?? "-" },
              { label: "Hosts", value: (link.hosts || []).join(", ") || "-" },
              { label: "App", value: link.app || "-" },
            ]}
          />
        </div>
        <div className="space-y-1.5">
          <SectionTitle>Connection events</SectionTitle>
          <BarList data={opsBars} emptyText="No events for this connection." />
        </div>
        <div className="space-y-1.5">
          <SectionTitle>Events over time</SectionTitle>
          <ColumnChart
            data={buckets.map((b) => ({
              label: b.label,
              value: b.events,
              secondary: b.alerts,
              hint: `${b.label}: ${b.events} event(s), ${b.alerts} alert(s)`,
            }))}
            showLegend
          />
        </div>
        <div className="space-y-1.5">
          <SectionTitle>Recent events</SectionTitle>
          <RecentEvents events={events} />
        </div>
      </>
    );
  }

  // scan link
  const cat = view.categories.find((c) => c.id === link.target);
  const relatedBars =
    cat?.key === "network"
      ? view.external_ips.map((ip) => ({ label: ip.ip, value: ip.event_count }))
      : cat?.key === "files"
        ? view.files.map((f) => ({ label: f.path, value: f.event_count }))
        : view.applications.map((a) => ({ label: a.name, value: a.event_count }));
  return (
    <>
      <Banner ok={link.harmless}>{link.description}</Banner>
      <KeyValueGrid
        rows={[
          { label: "Category", value: cat?.label || "-" },
          { label: "Items inspected", value: String(link.event_count) },
          { label: "Harmful events", value: String(link.alert_count) },
          { label: "Verdict", value: link.harmless ? "Clean" : "Threat found" },
        ]}
      />
      <div className="space-y-1.5">
        <SectionTitle>What AI-SOAR checked</SectionTitle>
        <BarList data={relatedBars} emptyText="Nothing to inspect yet." />
      </div>
      <div className="space-y-1.5">
        <SectionTitle>Events reviewed over time</SectionTitle>
        <ColumnChart
          data={buckets.map((b) => ({
            label: b.label,
            value: b.events,
            secondary: b.alerts,
            hint: `${b.label}: ${b.events} event(s), ${b.alerts} harmful`,
          }))}
          showLegend
        />
      </div>
    </>
  );
}

function findHeader(focus: { kind: "node" | "link"; id: string }, view: SystemView) {
  if (focus.kind === "node") {
    if (focus.id === "system-core")
      return { icon: <Server className="size-3.5" />, color: view.system.harmless ? "#6366f1" : "#ef4444", title: view.system.label, subtitle: view.system.hostname };
    if (focus.id === "ai-soar")
      return { icon: <ShieldCheck className="size-3.5" />, color: "#8b5cf6", title: "AI-SOAR Agent", subtitle: view.ai_soar.verdict };
    const cat = view.categories.find((c) => c.id === focus.id);
    if (cat)
      return {
        icon: cat.key === "network" ? <Network className="size-3.5" /> : cat.key === "files" ? <FileText className="size-3.5" /> : <AppWindow className="size-3.5" />,
        color: cat.harmless ? "#0ea5e9" : "#ef4444",
        title: cat.label,
        subtitle: cat.description,
      };
    const app = view.applications.find((a) => a.id === focus.id);
    if (app)
      return {
        icon: <Activity className="size-3.5" />,
        color: app.harmless ? "#10b981" : "#ef4444",
        title: app.name,
        subtitle: `Local application · ${app.hosts.join(", ")}`,
      };
    const ip = view.external_ips.find((i) => i.id === focus.id);
    if (ip)
      return {
        icon: <Globe className="size-3.5" />,
        color: ip.harmless ? "#64748b" : "#ef4444",
        title: ip.ip,
        subtitle: `External IP · ${ip.directions.join(", ") || "connection"}`,
      };
    const file = view.files.find((f) => f.id === focus.id);
    if (file)
      return {
        icon: <FileText className="size-3.5" />,
        color: file.harmless ? "#f59e0b" : "#ef4444",
        title: file.path,
        subtitle: "File activity",
      };
    return null;
  }
  if (focus.id.startsWith("file-cat-")) {
    const file = view.files.find((f) => f.id === focus.id.replace(/^file-cat-/, ""));
    if (file)
      return {
        icon: <FileText className="size-3.5" />,
        color: file.harmless ? "#f59e0b" : "#ef4444",
        title: file.path,
        subtitle: "File activity",
      };
  }
  const link = view.links.find((l) => l.id === focus.id);
  if (!link) return null;
  if (link.kind === "app-system")
    return {
      icon: <Activity className="size-3.5" />,
      color: link.harmless ? "#10b981" : "#ef4444",
      title: `How ${link.app} uses the system`,
      subtitle: "Application → System link",
    };
  if (link.kind === "app-ip")
    return {
      icon: <Globe className="size-3.5" />,
      color: link.harmless ? "#64748b" : "#ef4444",
      title: `${link.app} ↔ ${link.ip}`,
      subtitle: "Application → External IP link",
    };
  const cat = view.categories.find((c) => c.id === link.target);
  return {
    icon: <ShieldCheck className="size-3.5" />,
    color: "#8b5cf6",
    title: `AI-SOAR scan: ${cat?.label || "activity"}`,
    subtitle: "AI-SOAR → Category link",
  };
}

export default function DrillPanel({ view }: { view: SystemView }) {
  const focus = useSceneStore((s) => s.focus);
  const setFocus = useSceneStore((s) => s.setFocus);

  if (!focus) return null;
  const header = findHeader(focus, view);
  if (!header) return null;
  const close = () => setFocus(null);

  let body: ReactNode = null;
  if (focus.kind === "node") {
    if (focus.id === "system-core") body = <SystemDetails view={view} />;
    else if (focus.id === "ai-soar") body = <AiDetails view={view} />;
    else {
      const cat = view.categories.find((c) => c.id === focus.id);
      const app = view.applications.find((a) => a.id === focus.id);
      const ip = view.external_ips.find((i) => i.id === focus.id);
      const file = view.files.find((f) => f.id === focus.id);
      if (cat) body = <CategoryDetails view={view} category={cat} />;
      else if (app) body = <AppDetails view={view} app={app} />;
      else if (ip) body = <IpDetails view={view} ip={ip} />;
      else if (file) body = <FileDetails view={view} file={file} />;
    }
  } else if (focus.id.startsWith("file-cat-")) {
    const file = view.files.find((f) => f.id === focus.id.replace(/^file-cat-/, ""));
    if (file) body = <FileDetails view={view} file={file} />;
  } else {
    const link = view.links.find((l) => l.id === focus.id);
    if (link) body = <LinkDetails view={view} link={link} />;
  }

  if (!body) return null;

  return (
    <PanelShell
      icon={header.icon}
      color={header.color}
      title={header.title}
      subtitle={header.subtitle}
      onClose={close}
    >
      {body}
    </PanelShell>
  );
}
