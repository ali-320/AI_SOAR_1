"use client";

import { Activity, AppWindow, Crosshair, Layers, PieChart as PieIcon } from "lucide-react";
import { useTheme } from "next-themes";
import type { ReactNode } from "react";
import { useEffect, useMemo, useState } from "react";
import { createPortal } from "react-dom";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import type { AlertRecord, Metrics, SystemEvent, SystemView } from "@/lib/api";
import { SEVERITY_COLORS, SEVERITY_ORDER } from "@/lib/format";
import { buildAlertBuckets, buildEventBuckets } from "@/lib/series";
import { cx } from "@/lib/utils";

interface SummaryRow {
  label: string;
  value: string;
}

function SummaryPortal({
  x,
  y,
  title,
  subtitle,
  rows,
  color,
}: {
  x: number;
  y: number;
  title: string;
  subtitle?: string;
  rows: SummaryRow[];
  color?: string;
}) {
  if (typeof document === "undefined") return null;
  return createPortal(
    <div
      className="pointer-events-none fixed z-[85] w-[270px] rounded-2xl border border-indigo-200/80 bg-gradient-to-br from-white/95 via-white/95 to-indigo-50/90 px-3.5 py-3 shadow-[0_20px_50px_-12px_rgba(79,70,229,0.4)] backdrop-blur-md dark:border-indigo-400/25 dark:from-gray-950/95 dark:via-gray-950/95 dark:to-indigo-950/80"
      style={{ left: x, top: y }}
      role="status"
    >
      <div className="flex items-center gap-2 text-xs font-semibold text-gray-900 dark:text-gray-50">
        {color && <span className="size-2.5 shrink-0 rounded-full" style={{ backgroundColor: color }} />}
        <span className="truncate">{title}</span>
      </div>
      {subtitle && (
        <p className="mt-1 text-[10px] leading-snug text-gray-500 dark:text-gray-400">{subtitle}</p>
      )}
      <dl className="mt-2.5 space-y-1.5">
        {rows.map((r) => (
          <div key={r.label} className="flex items-center justify-between gap-3 text-[11px]">
            <dt className="text-gray-500 dark:text-gray-400">{r.label}</dt>
            <dd className="max-w-[150px] truncate text-right font-medium text-gray-800 dark:text-gray-100">
              {r.value}
            </dd>
          </div>
        ))}
      </dl>
    </div>,
    document.body,
  );
}

function ChartShell({
  title,
  subtitle,
  value,
  icon,
  children,
  className,
}: {
  title: string;
  subtitle?: string;
  value?: string;
  icon: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section
      className={cx(
        "card-surface flex flex-col p-5 hover:-translate-y-0.5 hover:shadow-lg hover:shadow-indigo-500/10",
        className,
      )}
    >
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <div className="flex items-center gap-2.5 text-[11px] font-semibold uppercase tracking-wider text-gray-500 dark:text-gray-400">
            <span className="inline-flex size-7 shrink-0 items-center justify-center rounded-lg bg-gradient-to-br from-indigo-500 to-violet-600 text-white shadow-sm shadow-indigo-500/30">
              {icon}
            </span>
            {title}
          </div>
          {subtitle && (
            <p className="mt-1.5 text-[11px] leading-relaxed text-gray-400 dark:text-gray-500">
              {subtitle}
            </p>
          )}
        </div>
        {value && (
          <div className="shrink-0 rounded-lg bg-gradient-to-r from-indigo-50 to-violet-50 px-2.5 py-1 font-mono text-xs font-semibold text-indigo-700 ring-1 ring-indigo-500/15 dark:from-indigo-500/15 dark:to-violet-500/15 dark:text-indigo-200 dark:ring-indigo-400/20">
            {value}
          </div>
        )}
      </div>
      <div className="mt-4 flex flex-1 flex-col justify-center">{children}</div>
    </section>
  );
}

function EmptyChart({ text }: { text: string }) {
  return (
    <div className="flex h-52 flex-col items-center justify-center rounded-xl border border-dashed border-slate-300/80 bg-white/40 px-5 text-center text-[11px] leading-relaxed text-gray-400 dark:border-white/10 dark:bg-white/[0.02] dark:text-gray-500">
      {text}
    </div>
  );
}

function usePointer() {
  const [pos, setPos] = useState({ x: 0, y: 0 });
  const onMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    setPos({
      x: Math.max(8, Math.min(e.clientX + 16, vw - 270)),
      y: Math.max(8, Math.min(e.clientY + 18, vh - 180)),
    });
  };
  return { pos, onMouseMove };
}

const TECHNIQUE_NAMES: Record<string, string> = {
  T1548: "Abuse Elevation Control Mechanism",
  T1059: "Command and Scripting Interpreter",
  T1552: "Unsecured Credentials",
  "T1070.004": "Indicator Removal: File Deletion",
  T1071: "Application Layer Protocol",
  T1222: "File and Directory Permissions Modification",
  T1620: "Reflective Code Loading / FS Manipulation",
  T1562: "Impair Defenses",
};

export default function ChartCards({
  metrics,
  alerts,
  events,
  view,
}: {
  metrics: Metrics | null;
  alerts: AlertRecord[];
  events: SystemEvent[];
  view: SystemView | null;
}) {
  const { resolvedTheme } = useTheme();
  const [mounted, setMounted] = useState(false);
  useEffect(() => setMounted(true), []);

  const dark = resolvedTheme === "dark";
  const gridStroke = dark ? "#1f2937" : "#e5e7eb";
  const tickFill = dark ? "#94a3b8" : "#64748b";
  const cursorFill = dark ? "rgba(148,163,184,0.08)" : "rgba(15,23,42,0.04)";

  // Timeline -------------------------------------------------------------
  const timelineData = useMemo(() => {
    const sourceEvents = events.length ? events : view?.events || [];
    if (sourceEvents.length) {
      const buckets = buildEventBuckets(sourceEvents);
      return buckets.map((b) => ({
        label: b.label,
        Events: b.events,
        Alerts: b.alerts,
        avgScore: Math.round(b.avgScore * 100),
        avgRisk: 0,
      }));
    }
    const buckets = buildAlertBuckets(
      alerts.map((a) => ({ timestamp: a.timestamp, risk_score: a.risk_score })),
    );
    return buckets.map((b) => ({
      label: b.label,
      Events: 0,
      Alerts: b.alerts,
      avgScore: Math.round(b.avgScore * 100),
      avgRisk: 0,
    }));
  }, [events, view?.events, alerts]);

  // Severity -------------------------------------------------------------
  const severityData = useMemo(() => {
    const breakdown = metrics?.severity_breakdown || {};
    return SEVERITY_ORDER.map((sev) => ({
      name: sev,
      value: Number(breakdown[sev] || 0),
      color: SEVERITY_COLORS[sev],
    })).filter((d) => d.value > 0);
  }, [metrics]);
  const severityTotal = severityData.reduce((s, d) => s + d.value, 0);

  // Techniques -----------------------------------------------------------
  const techniqueInfo = useMemo(() => {
    const map = new Map<string, { name: string; tactic: string }>();
    alerts.forEach((a) => {
      (a.mitre_techniques || []).forEach((t) => {
        if (!map.has(t.id)) map.set(t.id, { name: t.name, tactic: t.tactic });
      });
    });
    return map;
  }, [alerts]);

  const techniqueData = useMemo(() => {
    const src = metrics?.top_mitre_techniques || {};
    const total = Object.values(src).reduce((s, v) => s + Number(v || 0), 0);
    return Object.entries(src)
      .map(([name, value]) => {
        const info = techniqueInfo.get(name);
        return {
          name,
          value: Number(value || 0),
          techniqueName: info?.name || TECHNIQUE_NAMES[name] || "MITRE ATT&CK technique",
          tactic: info?.tactic || "-",
          total,
        };
      })
      .filter((d) => d.value > 0)
      .sort((a, b) => b.value - a.value)
      .slice(0, 6);
  }, [metrics, techniqueInfo]);

  // Tactics --------------------------------------------------------------
  const tacticData = useMemo(() => {
    const counts = new Map<string, number>();
    alerts.forEach((a) => {
      const key = a.primary_tactic || "Unknown";
      counts.set(key, (counts.get(key) || 0) + 1);
    });
    const total = alerts.length || 1;
    return Array.from(counts.entries())
      .map(([name, value]) => ({ name, value, total }))
      .sort((a, b) => b.value - a.value)
      .slice(0, 6);
  }, [alerts]);

  // Applications ---------------------------------------------------------
  const appData = useMemo(() => {
    const apps = view?.applications || [];
    return [...apps]
      .sort((a, b) => b.event_count - a.event_count)
      .slice(0, 6)
      .map((a) => ({
        name: a.name,
        value: a.event_count,
        alerts: a.alert_count,
        harmless: a.harmless,
        color: a.harmless ? "#10b981" : "#ef4444",
        ops: Object.entries(a.events_by_name)
          .sort((x, y) => y[1] - x[1])
          .map(([k, v]) => `${k} ×${v}`)
          .join(", "),
      }));
  }, [view]);

  const timelineHover = usePointer();
  const severityHover = usePointer();
  const techniqueHover = usePointer();
  const tacticHover = usePointer();
  const appHover = usePointer();

  const totalEvents = metrics?.events_processed ?? 0;
  const totalAlerts = metrics?.total_alerts ?? 0;

  if (!mounted) {
    return (
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
        {Array.from({ length: 5 }).map((_, i) => (
          <div
            key={i}
            className={cx(
              "card-surface h-72 animate-pulse bg-gray-100/70 dark:bg-gray-900",
              i === 0 && "lg:col-span-2",
            )}
          />
        ))}
      </div>
    );
  }

  return (
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
      {/* 1. Events over time */}
      <ChartShell
        className="lg:col-span-2"
        title="Analyzed Events Over Time"
        subtitle="Hover the graph to see one time step. Data fills step by step during a simulation."
        value={`${totalEvents} events`}
        icon={<Activity className="size-3.5" />}
      >
        {timelineData.length ? (
          <div className="h-64" onMouseMove={timelineHover.onMouseMove}>
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={timelineData} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
                <defs>
                  <linearGradient id="gradEvents" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#6366f1" stopOpacity={0.35} />
                    <stop offset="95%" stopColor="#6366f1" stopOpacity={0.02} />
                  </linearGradient>
                  <linearGradient id="gradAlerts" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#ef4444" stopOpacity={0.35} />
                    <stop offset="95%" stopColor="#ef4444" stopOpacity={0.02} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} vertical={false} />
                <XAxis
                  dataKey="label"
                  tick={{ fontSize: 10, fill: tickFill }}
                  tickLine={false}
                  axisLine={false}
                  minTickGap={28}
                />
                <YAxis
                  allowDecimals={false}
                  tick={{ fontSize: 10, fill: tickFill }}
                  tickLine={false}
                  axisLine={false}
                  width={36}
                />
                <Tooltip
                  cursor={{ stroke: dark ? "#334155" : "#cbd5e1", strokeDasharray: "3 3" }}
                  content={(props: any) => {
                    if (!props.active || !props.payload?.length) return null;
                    const d = props.payload[0].payload;
                    const rows: SummaryRow[] = [
                      { label: "Events analyzed", value: String(d.Events) },
                      { label: "Alerts raised", value: String(d.Alerts) },
                    ];
                    if (d.avgScore > 0) {
                      rows.push({ label: "Avg AI score", value: `${d.avgScore}%` });
                    }
                    return (
                      <SummaryPortal
                        x={timelineHover.pos.x}
                        y={timelineHover.pos.y}
                        title={`Time step ${d.label}`}
                        subtitle="Hover detail for this part of the timeline"
                        color="#6366f1"
                        rows={rows}
                      />
                    );
                  }}
                />
                <Area
                  type="monotone"
                  dataKey="Events"
                  stroke="#6366f1"
                  strokeWidth={2}
                  fill="url(#gradEvents)"
                  isAnimationActive={false}
                />
                <Area
                  type="monotone"
                  dataKey="Alerts"
                  stroke="#ef4444"
                  strokeWidth={2}
                  fill="url(#gradAlerts)"
                  isAnimationActive={false}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <EmptyChart text="No events yet. Start a simulation to see the timeline fill over time." />
        )}
        <div className="mt-4 flex flex-wrap items-center gap-5 text-[10px] text-gray-500 dark:text-gray-400">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-1 w-4 rounded-full bg-indigo-500" /> Events analyzed
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-1 w-4 rounded-full bg-red-500" /> Alerts raised
          </span>
          <span className="ml-auto">Step bucket = equal time slice of current session</span>
        </div>
      </ChartShell>

      {/* 2. Severity distribution */}
      <ChartShell
        title="Severity Distribution"
        subtitle="Hover a part of the donut for details."
        value={`${severityTotal} alerts`}
        icon={<PieIcon className="size-3.5" />}
      >
        {severityData.length ? (
          <div className="flex flex-col items-center gap-4 sm:flex-row lg:flex-col">
            <div className="h-48 w-full" onMouseMove={severityHover.onMouseMove}>
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={severityData}
                    dataKey="value"
                    nameKey="name"
                    innerRadius={48}
                    outerRadius={70}
                    paddingAngle={2}
                    stroke="none"
                    isAnimationActive={false}
                  >
                    {severityData.map((d) => (
                      <Cell key={d.name} fill={d.color} />
                    ))}
                  </Pie>
                  <Tooltip
                    cursor={false}
                    content={(props: any) => {
                      if (!props.active || !props.payload?.length) return null;
                      const d = props.payload[0].payload;
                      const share = severityTotal ? ((d.value / severityTotal) * 100).toFixed(1) : "0";
                      const threshold: Record<string, string> = {
                        CRITICAL: "Risk score 85-100",
                        HIGH: "Risk score 65-84",
                        MEDIUM: "Risk score 40-64",
                        LOW: "Risk score 0-39",
                      };
                      return (
                        <SummaryPortal
                          x={severityHover.pos.x}
                          y={severityHover.pos.y}
                          title={`${d.name} severity`}
                          subtitle={threshold[d.name]}
                          color={d.color}
                          rows={[
                            { label: "Alerts", value: String(d.value) },
                            { label: "Share of alerts", value: `${share}%` },
                            { label: "Share of all events", value: totalEvents ? `${((d.value / totalEvents) * 100).toFixed(1)}%` : "-" },
                          ]}
                        />
                      );
                    }}
                  />
                </PieChart>
              </ResponsiveContainer>
            </div>
            <ul className="grid w-full grid-cols-2 gap-2">
              {SEVERITY_ORDER.map((sev) => {
                const v = Number(metrics?.severity_breakdown?.[sev] || 0);
                return (
                  <li
                    key={sev}
                    className="flex items-center justify-between gap-2 rounded-lg bg-white/60 px-2.5 py-1.5 text-[10px] ring-1 ring-slate-200/60 dark:bg-white/[0.04] dark:ring-white/10"
                  >
                    <span className="inline-flex items-center gap-1.5 text-gray-600 dark:text-gray-300">
                      <span
                        className="size-2 rounded-sm"
                        style={{ backgroundColor: SEVERITY_COLORS[sev] }}
                      />
                      {sev}
                    </span>
                    <span className="font-mono font-semibold text-gray-700 dark:text-gray-200">{v}</span>
                  </li>
                );
              })}
            </ul>
          </div>
        ) : (
          <EmptyChart text="No alerts yet. The donut fills as detections arrive." />
        )}
      </ChartShell>

      {/* 3. Top MITRE techniques */}
      <ChartShell
        title="Top MITRE ATT&CK Techniques"
        subtitle="Count of alerts for each technique."
        value={`${techniqueData.length} techniques`}
        icon={<Crosshair className="size-3.5" />}
      >
        {techniqueData.length ? (
          <div className="h-52" onMouseMove={techniqueHover.onMouseMove}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={techniqueData}
                layout="vertical"
                margin={{ top: 2, right: 16, left: 4, bottom: 0 }}
                barSize={18}
              >
                <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} horizontal={false} />
                <XAxis
                  type="number"
                  allowDecimals={false}
                  tick={{ fontSize: 10, fill: tickFill }}
                  tickLine={false}
                  axisLine={false}
                />
                <YAxis
                  type="category"
                  dataKey="name"
                  width={72}
                  tick={{ fontSize: 10, fill: tickFill }}
                  tickLine={false}
                  axisLine={false}
                />
                <Tooltip
                  cursor={{ fill: cursorFill }}
                  content={(props: any) => {
                    if (!props.active || !props.payload?.length) return null;
                    const d = props.payload[0].payload;
                    const share = d.total ? ((d.value / d.total) * 100).toFixed(1) : "0";
                    return (
                      <SummaryPortal
                        x={techniqueHover.pos.x}
                        y={techniqueHover.pos.y}
                        title={`${d.name} — ${d.techniqueName}`}
                        subtitle={`Tactic: ${d.tactic}`}
                        color="#6366f1"
                        rows={[
                          { label: "Alerts", value: String(d.value) },
                          { label: "Share of alerts", value: `${share}%` },
                          { label: "Technique ID", value: d.name },
                        ]}
                      />
                    );
                  }}
                />
                <Bar dataKey="value" radius={[0, 4, 4, 0]} isAnimationActive={false}>
                  {techniqueData.map((d, i) => (
                    <Cell key={d.name} fill={["#6366f1", "#8b5cf6", "#0ea5e9", "#f59e0b", "#ef4444", "#10b981"][i % 6]} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <EmptyChart text="No techniques mapped yet." />
        )}
      </ChartShell>

      {/* 4. MITRE tactics */}
      <ChartShell
        title="MITRE Tactics"
        subtitle="Alert count by attacker goal."
        value={`${tacticData.length} tactics`}
        icon={<Layers className="size-3.5" />}
      >
        {tacticData.length ? (
          <div className="h-52" onMouseMove={tacticHover.onMouseMove}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={tacticData}
                layout="vertical"
                margin={{ top: 2, right: 16, left: 4, bottom: 0 }}
                barSize={16}
              >
                <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} horizontal={false} />
                <XAxis
                  type="number"
                  allowDecimals={false}
                  tick={{ fontSize: 10, fill: tickFill }}
                  tickLine={false}
                  axisLine={false}
                />
                <YAxis
                  type="category"
                  dataKey="name"
                  width={128}
                  tick={{ fontSize: 9, fill: tickFill }}
                  tickLine={false}
                  axisLine={false}
                />
                <Tooltip
                  cursor={{ fill: cursorFill }}
                  content={(props: any) => {
                    if (!props.active || !props.payload?.length) return null;
                    const d = props.payload[0].payload;
                    const share = d.total ? ((d.value / d.total) * 100).toFixed(1) : "0";
                    return (
                      <SummaryPortal
                        x={tacticHover.pos.x}
                        y={tacticHover.pos.y}
                        title={d.name}
                        subtitle="MITRE tactic from current alerts"
                        color="#8b5cf6"
                        rows={[
                          { label: "Alerts", value: String(d.value) },
                          { label: "Share of alerts", value: `${share}%` },
                        ]}
                      />
                    );
                  }}
                />
                <Bar dataKey="value" radius={[0, 4, 4, 0]} isAnimationActive={false}>
                  {tacticData.map((d, i) => (
                    <Cell key={d.name} fill={["#8b5cf6", "#0ea5e9", "#f59e0b", "#ef4444", "#10b981", "#6366f1"][i % 6]} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <EmptyChart text="No tactics mapped yet." />
        )}
      </ChartShell>

      {/* 5. Applications */}
      <ChartShell
        title="Monitored Applications"
        subtitle="Events per local process in the current session."
        value={`${view?.applications.length ?? 0} apps`}
        icon={<AppWindow className="size-3.5" />}
      >
        {appData.length ? (
          <div className="h-52" onMouseMove={appHover.onMouseMove}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={appData} margin={{ top: 8, right: 8, left: -22, bottom: 0 }} barSize={22}>
                <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} vertical={false} />
                <XAxis
                  dataKey="name"
                  tick={{ fontSize: 10, fill: tickFill }}
                  tickLine={false}
                  axisLine={false}
                  interval={0}
                />
                <YAxis
                  allowDecimals={false}
                  tick={{ fontSize: 10, fill: tickFill }}
                  tickLine={false}
                  axisLine={false}
                  width={34}
                />
                <Tooltip
                  cursor={{ fill: cursorFill }}
                  content={(props: any) => {
                    if (!props.active || !props.payload?.length) return null;
                    const d = props.payload[0].payload;
                    return (
                      <SummaryPortal
                        x={appHover.pos.x}
                        y={appHover.pos.y}
                        title={d.name}
                        subtitle={d.harmless ? "Clean application" : `${d.alerts} harmful event(s)`}
                        color={d.color}
                        rows={[
                          { label: "Events", value: String(d.value) },
                          { label: "Alerts", value: String(d.alerts) },
                          { label: "Syscalls", value: d.ops || "-" },
                        ]}
                      />
                    );
                  }}
                />
                <Bar dataKey="value" radius={[4, 4, 0, 0]} isAnimationActive={false}>
                  {appData.map((d) => (
                    <Cell key={d.name} fill={d.color} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <EmptyChart text="No applications analyzed yet. Run a simulation." />
        )}
        <div className="mt-4 flex items-center gap-5 text-[10px] text-gray-500 dark:text-gray-400">
          <span className="inline-flex items-center gap-1.5">
            <span className="size-2 rounded-sm bg-emerald-500" /> Clean
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="size-2 rounded-sm bg-red-500" /> Harmful
          </span>
          <span className="ml-auto">Total alerts: {totalAlerts}</span>
        </div>
      </ChartShell>
    </div>
  );
}
