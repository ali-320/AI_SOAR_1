"use client";

import {
  Activity,
  AlertTriangle,
  Ban,
  BarChart3,
  CheckCircle2,
  ClipboardCheck,
  Filter,
  Gauge,
  LayoutDashboard,
  Play,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  Square,
  Ticket,
  Timer,
  Workflow,
  FileText,
} from "lucide-react";
import type { ReactNode } from "react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import ThemeToggle from "@/components/ThemeToggle";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import { ProgressBar } from "@/components/ui/ProgressBar";
import { api } from "@/lib/api";
import type {
  AlertRecord,
  ApprovalRecord,
  AuditIntegrity,
  AuditRecord,
  EvaluationResult,
  LlmBenchmark,
  Metrics,
  PlaybookDef,
  ResponseState,
  Scenario,
  SystemView,
} from "@/lib/api";
import { formatMs, formatNumber, formatTime } from "@/lib/format";
import { cx } from "@/lib/utils";

import ApprovalsPanel from "./ApprovalsPanel";
import AuditPanel from "./AuditPanel";
import ChartCards from "./ChartCards";
import CustomSimulation from "./CustomSimulation";
import ModelsPanel from "./ModelsPanel";
import RecentTable from "./RecentTable";
import ResponsePanel from "./ResponsePanel";
import System3D from "@/components/three/System3D";

type TabId = "command" | "approvals" | "response" | "models" | "audit";

interface SimState {
  running: boolean;
  scenarioId: string | null;
  step: number;
  total: number;
  label: string;
  alerted?: number;
  done?: boolean;
}

const IDLE_SIM: SimState = {
  running: false,
  scenarioId: null,
  step: 0,
  total: 0,
  label: "",
};

function StatCard({
  label,
  value,
  hint,
  icon,
  accent,
}: {
  label: string;
  value: string;
  hint: string;
  icon: ReactNode;
  accent: string;
}) {
  return (
    <div className="card-surface flex items-start gap-4 p-4 hover:-translate-y-0.5 hover:shadow-lg hover:shadow-indigo-500/10 sm:p-5">
      <span
        className={cx(
          "inline-flex size-10 shrink-0 items-center justify-center rounded-xl shadow-md",
          accent,
        )}
      >
        {icon}
      </span>
      <div className="min-w-0">
        <div className="text-[10px] font-semibold uppercase tracking-wider text-gray-500 dark:text-gray-400">
          {label}
        </div>
        <div className="mt-1.5 font-mono text-2xl font-bold leading-none text-gray-900 dark:text-gray-50">
          {value}
        </div>
        <div className="mt-2 truncate text-[11px] text-gray-400 dark:text-gray-500" title={hint}>
          {hint}
        </div>
      </div>
    </div>
  );
}

function DetectorStatusBanner({ metrics }: { metrics: Metrics | null }) {
  if (!metrics) return null;
  const active = metrics.detector_model_active === true;
  return (
    <section
      className={cx(
        "flex flex-col gap-3 rounded-2xl border px-4 py-3.5 shadow-sm sm:flex-row sm:items-center sm:justify-between",
        active
          ? "border-emerald-200 bg-emerald-50/70 dark:border-emerald-500/30 dark:bg-emerald-500/10"
          : "border-amber-200 bg-amber-50/80 dark:border-amber-500/30 dark:bg-amber-500/10",
      )}
    >
      <div className="flex items-start gap-3">
        <span
          className={cx(
            "mt-0.5 inline-flex size-8 shrink-0 items-center justify-center rounded-xl text-white shadow-sm",
            active
              ? "bg-gradient-to-br from-emerald-500 to-teal-600 shadow-emerald-500/30"
              : "bg-gradient-to-br from-amber-500 to-orange-600 shadow-amber-500/30",
          )}
        >
          {active ? <CheckCircle2 className="size-4" /> : <AlertTriangle className="size-4" />}
        </span>
        <div className="min-w-0">
          <div className="text-xs font-semibold text-gray-900 dark:text-gray-50">
            {active ? "Live detector model worked" : "Heuristic fallback was used"}
          </div>
          <p className="mt-1 max-w-3xl text-[11px] leading-relaxed text-gray-600 dark:text-gray-300">
            {active
              ? `The trained detector model (${metrics.detector_engine}) loaded and scored the events.`
              : `The trained detector model did not load, so AI-SOAR used heuristic rules (${metrics.detector_engine}) instead. Check the model file and restart the backend.`}
          </p>
        </div>
      </div>
      <Badge variant={active ? "success" : "warning"} className="shrink-0 gap-1.5 px-2 py-1">
        {active ? <CheckCircle2 className="size-3.5" /> : <AlertTriangle className="size-3.5" />}
        {active ? "MODEL ACTIVE" : "HEURISTIC FALLBACK"}
      </Badge>
    </section>
  );
}

export default function Dashboard() {
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [lastUpdated, setLastUpdated] = useState<number>(0);

  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const [alerts, setAlerts] = useState<AlertRecord[]>([]);
  const [view, setView] = useState<SystemView | null>(null);
  const [approvals, setApprovals] = useState<ApprovalRecord[]>([]);
  const [playbooks, setPlaybooks] = useState<PlaybookDef[]>([]);
  const [state, setState] = useState<ResponseState | null>(null);
  const [audit, setAudit] = useState<AuditRecord[]>([]);

  const [scenarios, setScenarios] = useState<Scenario[]>([]);
  const [results, setResults] = useState<EvaluationResult | null>(null);
  const [llmBenchmark, setLlmBenchmark] = useState<LlmBenchmark | null>(null);

  const [tab, setTab] = useState<TabId>("command");
  const [selectedScenario, setSelectedScenario] = useState("priv_esc");
  const [sim, setSim] = useState<SimState>(IDLE_SIM);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [decidingId, setDecidingId] = useState<string | null>(null);
  const [verifying, setVerifying] = useState(false);
  const [verification, setVerification] = useState<AuditIntegrity | null>(null);

  const runIdRef = useRef(0);
  const reqSeqRef = useRef(0);

  const refreshAll = useCallback(async (initial = false) => {
    const seq = ++reqSeqRef.current;
    if (initial) setLoading(true);
    const settled = await Promise.allSettled([
      api.metrics(),
      api.alerts(150),
      api.system(),
      api.approvals(),
      api.playbooks(),
      api.state(),
      api.audit(120),
    ]);
    if (seq !== reqSeqRef.current) return;
    const [m, a, v, ap, pb, st, au] = settled;
    if (m.status === "fulfilled") setMetrics(m.value);
    if (a.status === "fulfilled") setAlerts(a.value);
    if (v.status === "fulfilled") setView(v.value);
    if (ap.status === "fulfilled") setApprovals(ap.value);
    if (pb.status === "fulfilled") setPlaybooks(pb.value);
    if (st.status === "fulfilled") setState(st.value);
    if (au.status === "fulfilled") setAudit(au.value);
    const coreFailed = [m, a, v].some((r) => r.status === "rejected");
    setError(
      coreFailed
        ? "Cannot reach the local AI-SOAR server. Check that the Flask backend is running on port 5000."
        : null,
    );
    setLastUpdated(Date.now());
    if (initial) setLoading(false);
  }, []);

  useEffect(() => {
    refreshAll(true);
    api
      .scenarios()
      .then((list) => {
        setScenarios(list);
        setSelectedScenario((prev) =>
          list.some((s) => s.id === prev) ? prev : (list[0]?.id ?? prev),
        );
      })
      .catch(() => {
        /* scenarios are optional on the first load */
      });
    api
      .results()
      .then(setResults)
      .catch(() => {});
    api
      .llmBenchmark()
      .then(setLlmBenchmark)
      .catch(() => {});
    const timer = window.setInterval(() => {
      refreshAll(false);
    }, 5000);
    return () => {
      window.clearInterval(timer);
      runIdRef.current += 1;
    };
  }, [refreshAll]);

  const currentScenario = useMemo(
    () => scenarios.find((s) => s.id === selectedScenario) || null,
    [scenarios, selectedScenario],
  );

  const sleep = (ms: number) =>
    new Promise<void>((resolve) => {
      window.setTimeout(resolve, ms);
    });

  async function runScenario() {
    if (sim.running || !scenarios.length) return;
    const sc = scenarios.find((s) => s.id === selectedScenario);
    if (!sc || !sc.steps.length) return;
    const runId = ++runIdRef.current;
    setError(null);
    setSim({
      running: true,
      scenarioId: sc.id,
      step: 0,
      total: sc.steps.length,
      label: `Preparing “${sc.name}”…`,
      alerted: 0,
      done: false,
    });
    const startedAt = performance.now();
    let alerted = 0;
    try {
      for (let i = 0; i < sc.steps.length; i += 1) {
        const step = sc.steps[i];
        const dueAt = step.offset * 1000;
        const wait = dueAt - (performance.now() - startedAt);
        if (wait > 0) await sleep(wait);
        if (runIdRef.current !== runId) return;
        setSim((prev) => ({
          ...prev,
          step: i + 1,
          label: step.label,
        }));
        const res = await api.ingest(step.event as unknown as Record<string, unknown>);
        if (res?.alerted) alerted += 1;
        if (runIdRef.current !== runId) return;
        setSim((prev) => ({ ...prev, alerted }));
        await refreshAll(false);
      }
      if (runIdRef.current !== runId) return;
      setSim({
        running: false,
        scenarioId: sc.id,
        step: sc.steps.length,
        total: sc.steps.length,
        label: `Finished “${sc.name}”. AI-SOAR raised ${alerted} alert(s) from ${sc.steps.length} event(s).`,
        alerted,
        done: true,
      });
      await refreshAll(false);
    } catch (e) {
      if (runIdRef.current !== runId) return;
      setError(e instanceof Error ? e.message : "Simulation failed.");
      setSim((prev) => ({
        ...prev,
        running: false,
        label: "Simulation stopped by an error.",
      }));
    }
  }

  function stopSimulation() {
    runIdRef.current += 1;
    setSim((prev) => ({
      ...prev,
      running: false,
      label: "Simulation stopped. Run it again or reset the demo state.",
    }));
  }

  function openCustomSimulation() {
    setTab("command");
    window.setTimeout(() => {
      document.getElementById("custom-simulation")?.scrollIntoView({
        behavior: "smooth",
        block: "start",
      });
    }, 80);
  }

  async function handleReset() {
    if (
      !window.confirm(
        "Reset demo data? This clears alerts, approvals, blocked IPs and activity. The audit chain is kept.",
      )
    ) {
      return;
    }
    runIdRef.current += 1;
    setSim(IDLE_SIM);
    setBusyAction("reset");
    try {
      await api.reset();
      await refreshAll(false);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Reset failed.");
    } finally {
      setBusyAction(null);
    }
  }

  async function handleRefresh() {
    setBusyAction("refresh");
    try {
      await refreshAll(false);
    } finally {
      setBusyAction(null);
    }
  }

  async function handleDecide(id: string, approve: boolean) {
    setDecidingId(id);
    try {
      await api.decide(id, approve);
      await refreshAll(false);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Decision failed.");
    } finally {
      setDecidingId(null);
    }
  }

  async function handleVerify() {
    setVerifying(true);
    try {
      const res = await api.auditVerify();
      setVerification(res);
      await refreshAll(false);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Audit verification failed.");
    } finally {
      setVerifying(false);
    }
  }

  const llmLabel = metrics
    ? metrics.llm_backend === "ollama"
      ? `Ollama (${metrics.ollama_model})`
      : metrics.llm_backend === "llama_cpp"
        ? "llama.cpp local server"
        : "Deterministic fallback (offline)"
    : "loading…";

  const auditValid = metrics?.audit_integrity.valid ?? true;
  const pendingApprovals = approvals.filter((a) => a.status === "PENDING").length;

  const tabs: Array<{ id: TabId; label: string; icon: ReactNode; badge?: number }> = [
    { id: "command", label: "Command Center", icon: <LayoutDashboard className="size-3.5" /> },
    {
      id: "approvals",
      label: "Approvals",
      icon: <ShieldAlert className="size-3.5" />,
      badge: pendingApprovals,
    },
    { id: "response", label: "Response & Playbooks", icon: <Workflow className="size-3.5" /> },
    { id: "models", label: "Model Benchmarks", icon: <BarChart3 className="size-3.5" /> },
    { id: "audit", label: "Audit Ledger", icon: <FileText className="size-3.5" /> },
  ];

  const kpis: Array<{
    label: string;
    value: string;
    hint: string;
    icon: ReactNode;
    accent: string;
  }> = [
    {
      label: "Events processed",
      value: metrics ? formatNumber(metrics.events_processed) : "—",
      hint: "Analyzed by the hybrid detector",
      icon: <Activity className="size-4" />,
      accent: "bg-gradient-to-br from-indigo-500 to-blue-500 text-white shadow-indigo-500/30",
    },
    {
      label: "Alerts raised",
      value: metrics ? formatNumber(metrics.total_alerts) : "—",
      hint: `${metrics?.awaiting_approval ?? 0} awaiting approval`,
      icon: <ShieldAlert className="size-4" />,
      accent: "bg-gradient-to-br from-rose-500 to-red-600 text-white shadow-rose-500/30",
    },
    {
      label: "Suppressed (dedup)",
      value: metrics ? formatNumber(metrics.suppressed_alerts) : "—",
      hint: `Compression ${metrics ? metrics.alert_compression_ratio.toFixed(2) : "-"}×`,
      icon: <Filter className="size-4" />,
      accent: "bg-gradient-to-br from-emerald-500 to-teal-500 text-white shadow-emerald-500/30",
    },
    {
      label: "Blocked IPs",
      value: metrics ? formatNumber(metrics.blocked_ips_count) : "—",
      hint: `${metrics?.isolated_hosts_count ?? 0} host(s) isolated`,
      icon: <Ban className="size-4" />,
      accent: "bg-gradient-to-br from-violet-500 to-purple-600 text-white shadow-violet-500/30",
    },
    {
      label: "Pending approvals",
      value: metrics ? formatNumber(metrics.pending_approvals_count) : "—",
      hint: "Human decision needed",
      icon: <ClipboardCheck className="size-4" />,
      accent: "bg-gradient-to-br from-amber-400 to-orange-500 text-white shadow-amber-500/30",
    },
    {
      label: "Tickets",
      value: metrics ? formatNumber(metrics.tickets_count) : "—",
      hint: "Incident tickets opened",
      icon: <Ticket className="size-4" />,
      accent: "bg-gradient-to-br from-sky-500 to-cyan-500 text-white shadow-sky-500/30",
    },
    {
      label: "MTTD (avg)",
      value: metrics ? formatMs(metrics.mttd_ms) : "—",
      hint: "Mean time to detect",
      icon: <Timer className="size-4" />,
      accent: "bg-gradient-to-br from-indigo-500 to-violet-600 text-white shadow-indigo-500/30",
    },
    {
      label: "MTTR (avg)",
      value: metrics ? formatMs(metrics.mttr_ms) : "—",
      hint: "Mean time to respond",
      icon: <Gauge className="size-4" />,
      accent: "bg-gradient-to-br from-emerald-500 to-teal-500 text-white shadow-emerald-500/30",
    },
  ];

  const progressPct = sim.total ? (sim.step / sim.total) * 100 : 0;

  return (
    <main className="mx-auto max-w-[1560px] px-5 py-8 sm:px-8 sm:py-10">
      {/* Header */}
      <header className="flex flex-col gap-5 lg:flex-row lg:items-center lg:justify-between">
        <div className="flex items-start gap-4">
          <span className="inline-flex size-12 shrink-0 items-center justify-center rounded-2xl bg-gradient-to-br from-indigo-500 via-violet-500 to-fuchsia-500 text-white shadow-lg shadow-indigo-500/35 ring-1 ring-white/40">
            <ShieldCheck className="size-6" />
          </span>
          <div className="min-w-0">
            <h1 className="gradient-text text-xl font-extrabold tracking-tight sm:text-2xl">
              AI-SOAR Local SOC Command Center
            </h1>
            <p className="mt-1.5 max-w-3xl text-xs leading-relaxed text-gray-500 dark:text-gray-400">
              Detector engine: <span className="font-medium text-gray-700 dark:text-gray-300">{metrics?.detector_engine || "loading…"}</span>{" "}
              · LLM triage: <span className="font-medium text-gray-700 dark:text-gray-300">{llmLabel}</span>{" "}
              · {metrics?.playbooks_loaded ?? "–"} playbooks · {metrics?.iocs_loaded ?? "–"} IOCs
            </p>
            {error && (
              <p className="mt-2 inline-flex items-center gap-1.5 text-[11px] font-medium text-red-600 dark:text-red-400">
                <AlertTriangle className="size-3.5" />
                {error}
              </p>
            )}
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2.5">
          <Badge
            variant={
              metrics ? (metrics.detector_model_active ? "success" : "warning") : "neutral"
            }
            className="gap-1.5"
            title={
              metrics?.detector_model_active
                ? "The trained live detector model loaded and scored the events."
                : "The trained detector model is not loaded. Heuristic rules are used instead."
            }
          >
            {metrics ? (
              metrics.detector_model_active ? (
                <CheckCircle2 className="size-3.5" />
              ) : (
                <AlertTriangle className="size-3.5" />
              )
            ) : null}
            {metrics
              ? metrics.detector_model_active
                ? "Live detector model active"
                : "Heuristic fallback active"
              : "Detector: …"}
          </Badge>
          <Badge variant={auditValid ? "success" : "error"}>
            {auditValid
              ? `Audit chain OK (${metrics?.audit_integrity.total_records ?? 0})`
              : "Audit chain BROKEN"}
          </Badge>
          <Badge variant="neutral">
            {metrics ? (metrics.dry_run ? "Mode: DRY_RUN" : "Mode: ENFORCE") : "Mode: …"}
          </Badge>
          {lastUpdated > 0 && (
            <span className="text-[10px] text-gray-400 dark:text-gray-500">
              Updated {formatTime(lastUpdated / 1000)}
            </span>
          )}
          <ThemeToggle />
        </div>
      </header>
      <div className="gradient-divider mt-6" />

      {/* Tabs */}
      <nav
        className="scrollbar-thin mt-6 flex items-center gap-2 overflow-x-auto pb-1"
        aria-label="Dashboard sections"
      >
        {tabs.map((t) => (
          <button
            key={t.id}
            type="button"
            onClick={() => setTab(t.id)}
            className={cx(
              "inline-flex shrink-0 items-center gap-2 rounded-xl border px-4 py-2.5 text-xs font-semibold transition-all",
              tab === t.id
                ? "border-transparent bg-gradient-to-r from-indigo-600 to-violet-600 text-white shadow-md shadow-indigo-500/30 dark:from-indigo-500 dark:to-violet-500"
                : "border-transparent text-gray-500 hover:bg-white/70 hover:text-indigo-700 dark:text-gray-400 dark:hover:bg-white/5 dark:hover:text-indigo-300",
            )}
          >
            {t.icon}
            {t.label}
            {t.badge ? (
              <span className="rounded-full bg-amber-500 px-1.5 text-[10px] font-bold text-white">
                {t.badge}
              </span>
            ) : null}
          </button>
        ))}
      </nav>

      <div className="mt-7 space-y-7" key={tab}>
        {tab === "command" && (
          <>
            {/* Simulation control */}
            <section className="card-surface overflow-hidden p-5 sm:p-6">
              <div className="gradient-bar absolute inset-x-0 top-0 h-1 opacity-80" />
              <div className="flex flex-col gap-5 lg:flex-row lg:items-start lg:justify-between">
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2 text-[11px] font-semibold uppercase tracking-wider text-indigo-600 dark:text-indigo-400">
                    <span className="inline-flex size-6 items-center justify-center rounded-lg bg-gradient-to-br from-indigo-500 to-violet-600 text-white shadow-sm shadow-indigo-500/30">
                      <Play className="size-3" />
                    </span>
                    Live Simulation
                  </div>
                  <p className="mt-2 max-w-2xl text-xs leading-relaxed text-gray-500 dark:text-gray-400">
                    Pick a scenario and start it. Each step goes to the real AI-SOAR backend one at
                    a time. The cards, charts, 3D map and table fill up over time.
                  </p>
                  <div className="mt-4 flex flex-col gap-3 sm:flex-row sm:items-center">
                    <label
                      htmlFor="scenario-select"
                      className="text-[11px] font-semibold text-gray-600 dark:text-gray-300"
                    >
                      Scenario
                    </label>
                    <select
                      id="scenario-select"
                      value={selectedScenario}
                      disabled={sim.running || !scenarios.length}
                      onChange={(e) => setSelectedScenario(e.target.value)}
                      className="w-full rounded-xl border border-slate-200 bg-white/90 px-3 py-2 text-xs font-medium text-gray-800 shadow-sm disabled:opacity-60 dark:border-white/10 dark:bg-gray-950/80 dark:text-gray-100 sm:w-72"
                    >
                      {!scenarios.length && <option value="priv_esc">Loading scenarios…</option>}
                      {scenarios.map((s) => (
                        <option key={s.id} value={s.id}>
                          {s.name}
                        </option>
                      ))}
                    </select>
                    {currentScenario && (
                      <div className="flex flex-wrap items-center gap-2 text-[10px] text-gray-500 dark:text-gray-400">
                        <Badge variant={currentScenario.severity_hint.includes("CLEAN") ? "success" : "warning"}>
                          {currentScenario.severity_hint}
                        </Badge>
                        <span>{currentScenario.steps.length} steps</span>
                      </div>
                    )}
                  </div>
                  {currentScenario && (
                    <p className="mt-3 max-w-3xl text-[11px] leading-relaxed text-gray-600 dark:text-gray-300">
                      {currentScenario.description}
                    </p>
                  )}
                </div>

                <div className="flex shrink-0 flex-wrap items-center gap-2.5">
                  {sim.running ? (
                    <Button
                      type="button"
                      variant="destructive"
                      className="h-9 px-3 text-xs"
                      onClick={stopSimulation}
                    >
                      <Square className="mr-1.5 size-3.5" />
                      Stop simulation
                    </Button>
                  ) : (
                    <Button
                      type="button"
                      variant="primary"
                      className="h-10 px-4 text-xs"
                      disabled={!currentScenario || busyAction === "reset"}
                      onClick={runScenario}
                    >
                      <Play className="mr-1.5 size-3.5" />
                      Start simulation
                    </Button>
                  )}
                  <Button
                    type="button"
                    variant="secondary"
                    className="h-10 px-4 text-xs"
                    disabled={sim.running}
                    isLoading={busyAction === "refresh"}
                    loadingText="Refreshing…"
                    onClick={handleRefresh}
                  >
                    <RefreshCw className="mr-1.5 size-3.5" />
                    Refresh
                  </Button>
                  <Button
                    type="button"
                    variant="secondary"
                    className="h-10 px-4 text-xs text-red-600 dark:text-red-400"
                    isLoading={busyAction === "reset"}
                    loadingText="Resetting…"
                    onClick={handleReset}
                  >
                    <RotateCcw className="mr-1.5 size-3.5" />
                    Reset demo
                  </Button>
                </div>
              </div>

              {sim.total > 0 && (
                <div className="mt-5 rounded-xl border border-slate-200/70 bg-white/60 p-4 backdrop-blur-sm dark:border-white/10 dark:bg-white/[0.03]">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                    <span className="font-semibold text-gray-800 dark:text-gray-100">
                      {sim.running
                        ? `Running ${currentScenario?.name || "scenario"}: step ${sim.step} of ${sim.total}`
                        : sim.done
                          ? "Simulation complete"
                          : "Simulation"}
                    </span>
                    <span className="text-gray-500 dark:text-gray-400">
                      {sim.alerted ?? 0} alert(s) raised so far
                    </span>
                  </div>
                  <ProgressBar
                    value={progressPct}
                    variant={sim.done ? "success" : sim.running ? "default" : "neutral"}
                    showAnimation
                    className="mt-3"
                  />
                  <p className="mt-2 text-[11px] text-gray-500 dark:text-gray-400">
                    {sim.running ? `Current step: ${sim.label}` : sim.label}
                  </p>
                </div>
              )}
            </section>

            {/* Detector model status: live model or heuristic fallback */}
            <DetectorStatusBanner metrics={metrics} />

            {/* KPI cards */}
            <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 sm:gap-5 xl:grid-cols-4">
              {kpis.map((k) => (
                <StatCard key={k.label} {...k} />
              ))}
            </section>

            {/* Interactive chart cards */}
            {loading && !metrics ? (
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
            ) : (
              <ChartCards
                metrics={metrics}
                alerts={alerts}
                events={view?.events || []}
                view={view}
              />
            )}

            {/* 3D system map */}
            <section className="card-surface overflow-hidden p-5 sm:p-6">
              <div className="mb-5 flex flex-wrap items-start justify-between gap-4">
                <div>
                  <h2 className="flex items-center gap-2.5 text-base font-semibold text-gray-900 dark:text-gray-50">
                    <span className="gradient-bar inline-block h-5 w-1.5 rounded-full" />
                    3D System Map
                  </h2>
                  <p className="mt-2 max-w-4xl text-[11px] leading-relaxed text-gray-500 dark:text-gray-400">
                    A live view of the protected system and the activity AI-SOAR analyzes: network
                    connections, local applications and file activity. Hover any part for a summary
                    near the mouse. Click a node or line to zoom in and open its details panel.
                    Use <span className="font-semibold text-indigo-600 dark:text-indigo-300">Full screen</span>{" "}
                    to open the map across the whole screen.
                  </p>
                </div>
              </div>
              <System3D view={view} onOpenCustomSimulation={openCustomSimulation} />
            </section>

            {/* Custom simulation lab */}
            <CustomSimulation onUpdated={() => refreshAll(false)} />

            {/* Recent data table */}
            <RecentTable events={view?.events || []} alerts={alerts} />
          </>
        )}

        {tab === "approvals" && (
          <ApprovalsPanel
            approvals={approvals}
            busyId={decidingId}
            onDecide={handleDecide}
          />
        )}

        {tab === "response" && <ResponsePanel playbooks={playbooks} state={state} />}

        {tab === "models" && (
          <ModelsPanel
            results={results}
            llmBenchmark={llmBenchmark}
            metrics={metrics}
          />
        )}

        {tab === "audit" && (
          <AuditPanel
            audit={audit}
            integrity={metrics?.audit_integrity}
            verification={verification}
            verifying={verifying}
            onVerify={handleVerify}
          />
        )}
      </div>

      <footer className="mt-12 text-center text-[11px] text-gray-400 dark:text-gray-500">
        <div className="gradient-divider mb-5" />
        AI-SOAR local SOC platform · data comes from the local Flask API · pages refresh every 5
        seconds
      </footer>
    </main>
  );
}
