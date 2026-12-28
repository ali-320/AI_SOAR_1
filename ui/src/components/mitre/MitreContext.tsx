"use client";

import { ExternalLink, Network, ShieldAlert, X } from "lucide-react";
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react";
import { createPortal } from "react-dom";

import { Badge } from "@/components/ui/Badge";
import { api } from "@/lib/api";
import type { MitreTechnique, MitreTechniqueDetail } from "@/lib/api";
import { formatDateTime, formatScore } from "@/lib/format";
import { cx } from "@/lib/utils";

interface MitreContextValue {
  catalog: MitreTechnique[];
  getTechnique: (id?: string | null) => MitreTechnique | undefined;
  openTechnique: (id?: string | null) => void;
  refresh: () => Promise<void>;
}

const MitreContext = createContext<MitreContextValue | null>(null);

function cleanId(id?: string | null): string {
  return String(id || "").trim().toUpperCase();
}

export function MitreCatalogProvider({ children }: { children: ReactNode }) {
  const [catalog, setCatalog] = useState<MitreTechnique[]>([]);
  const [openId, setOpenId] = useState<string | null>(null);
  const [detail, setDetail] = useState<MitreTechniqueDetail | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const items = await api.mitre();
      setCatalog(items);
    } catch {
      /* keep existing catalogue when the backend is unreachable */
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  const getTechnique = useCallback(
    (id?: string | null) => {
      const key = cleanId(id);
      if (!key) return undefined;
      return catalog.find((item) => item.id.toUpperCase() === key);
    },
    [catalog],
  );

  const openTechnique = useCallback((id?: string | null) => {
    const key = cleanId(id);
    if (!key) return;
    setOpenId(key);
  }, []);

  useEffect(() => {
    if (!openId) return;
    let cancelled = false;
    setDetail(null);
    setError(null);
    setLoading(true);
    api
      .mitreDetail(openId)
      .then((res) => {
        if (!cancelled) setDetail(res);
      })
      .catch((e) => {
        if (cancelled) return;
        const fallback = catalog.find((item) => item.id.toUpperCase() === openId);
        if (fallback) {
          setDetail({
            ...fallback,
            events: fallback.events ?? 0,
            alerts: fallback.alerts ?? 0,
            apps: fallback.apps ?? [],
            recent_events: [],
          });
        }
        setError(e instanceof Error ? e.message : "Could not load technique details.");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [openId, catalog]);

  useEffect(() => {
    if (!openId) return;
    const previous = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpenId(null);
    };
    window.addEventListener("keydown", onKey);
    return () => {
      document.body.style.overflow = previous;
      window.removeEventListener("keydown", onKey);
    };
  }, [openId]);

  const value = useMemo<MitreContextValue>(
    () => ({ catalog, getTechnique, openTechnique, refresh }),
    [catalog, getTechnique, openTechnique, refresh],
  );

  const current = openId ? detail || catalog.find((item) => item.id.toUpperCase() === openId) : null;

  return (
    <MitreContext.Provider value={value}>
      {children}
      {openId && typeof document !== "undefined"
        ? createPortal(
            <div
              className="fixed inset-0 z-[130] flex items-start justify-center overflow-y-auto bg-slate-950/55 px-3 py-6 backdrop-blur-sm sm:px-6 sm:py-10"
              onMouseDown={(e) => {
                if (e.target === e.currentTarget) setOpenId(null);
              }}
              role="dialog"
              aria-modal="true"
              aria-label={`MITRE ATT&CK technique ${openId}`}
            >
              <div className="card-surface relative w-full max-w-4xl overflow-hidden !p-0 shadow-2xl shadow-indigo-950/30">
                <div className="gradient-bar absolute inset-x-0 top-0 h-1" />
                <div className="flex items-start justify-between gap-4 border-b border-slate-200/70 bg-gradient-to-r from-indigo-50/80 via-white to-violet-50/70 px-5 pb-5 pt-6 dark:border-white/10 dark:from-indigo-500/10 dark:via-gray-950 dark:to-violet-500/10 sm:px-7">
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="rounded-lg bg-indigo-600 px-2.5 py-1 font-mono text-xs font-bold text-white shadow-sm shadow-indigo-500/30">
                        {openId}
                      </span>
                      {current?.tactic && <Badge variant="default">{current.tactic}</Badge>}
                      <span className="text-[10px] font-semibold uppercase tracking-wider text-indigo-500 dark:text-indigo-300">
                        MITRE ATT&amp;CK technique
                      </span>
                    </div>
                    <h2 className="mt-2.5 text-lg font-extrabold leading-snug text-gray-900 dark:text-gray-50 sm:text-xl">
                      {current?.name || (loading ? "Loading technique…" : openId)}
                    </h2>
                    {current?.url && (
                      <a
                        href={current.url}
                        target="_blank"
                        rel="noreferrer"
                        className="mt-2 inline-flex items-center gap-1.5 text-[11px] font-medium text-indigo-600 hover:underline dark:text-indigo-300"
                      >
                        Open on attack.mitre.org
                        <ExternalLink className="size-3" />
                      </a>
                    )}
                  </div>
                  <button
                    type="button"
                    onClick={() => setOpenId(null)}
                    title="Close details"
                    aria-label="Close details"
                    className="inline-flex size-9 shrink-0 items-center justify-center rounded-xl border border-slate-200 bg-white/90 text-gray-500 shadow-sm transition-colors hover:bg-gray-100 hover:text-gray-900 dark:border-white/10 dark:bg-gray-900/80 dark:text-gray-400 dark:hover:bg-gray-800 dark:hover:text-gray-100"
                  >
                    <X className="size-4" />
                  </button>
                </div>

                <div className="max-h-[72vh] space-y-5 overflow-y-auto px-5 py-5 sm:px-7">
                  {error && !detail && !current && (
                    <p className="rounded-xl border border-red-200 bg-red-50 px-3 py-2 text-[11px] text-red-700 dark:border-red-500/30 dark:bg-red-500/10 dark:text-red-300">
                      {error}
                    </p>
                  )}
                  {error && (detail || current) && (
                    <p className="rounded-xl border border-amber-200 bg-amber-50 px-3 py-2 text-[11px] text-amber-700 dark:border-amber-500/30 dark:bg-amber-500/10 dark:text-amber-300">
                      Live mapping could not be refreshed ({error}). Showing saved catalogue data.
                    </p>
                  )}

                  {current ? (
                    <>
                      <div className="grid grid-cols-3 gap-3">
                        <div className="rounded-xl border border-indigo-100 bg-indigo-50/60 px-3 py-2.5 dark:border-indigo-500/20 dark:bg-indigo-500/10">
                          <div className="text-[9px] font-semibold uppercase tracking-wider text-indigo-500 dark:text-indigo-300">
                            Events mapped
                          </div>
                          <div className="mt-1 font-mono text-lg font-bold text-gray-900 dark:text-gray-50">
                            {detail?.events ?? current.events ?? 0}
                          </div>
                        </div>
                        <div className="rounded-xl border border-rose-100 bg-rose-50/60 px-3 py-2.5 dark:border-rose-500/20 dark:bg-rose-500/10">
                          <div className="text-[9px] font-semibold uppercase tracking-wider text-rose-500 dark:text-rose-300">
                            Alerts raised
                          </div>
                          <div className="mt-1 font-mono text-lg font-bold text-gray-900 dark:text-gray-50">
                            {detail?.alerts ?? current.alerts ?? 0}
                          </div>
                        </div>
                        <div className="rounded-xl border border-slate-200/80 bg-white/70 px-3 py-2.5 dark:border-white/10 dark:bg-white/[0.03]">
                          <div className="text-[9px] font-semibold uppercase tracking-wider text-gray-500 dark:text-gray-400">
                            Mapped apps
                          </div>
                          <div className="mt-1 font-mono text-lg font-bold text-gray-900 dark:text-gray-50">
                            {detail?.apps?.length ?? current.apps?.length ?? 0}
                          </div>
                        </div>
                      </div>

                      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                        <section className="rounded-2xl border border-slate-200/80 bg-white/70 p-4 dark:border-white/10 dark:bg-white/[0.03]">
                          <h3 className="text-[10px] font-semibold uppercase tracking-wider text-indigo-600 dark:text-indigo-300">
                            What this technique is
                          </h3>
                          <p className="mt-1.5 text-[12px] leading-relaxed text-gray-600 dark:text-gray-300">
                            {current.description || "No description available."}
                          </p>
                        </section>
                        <section className="rounded-2xl border border-slate-200/80 bg-white/70 p-4 dark:border-white/10 dark:bg-white/[0.03]">
                          <h3 className="text-[10px] font-semibold uppercase tracking-wider text-indigo-600 dark:text-indigo-300">
                            How AI-SOAR detects it
                          </h3>
                          <p className="mt-1.5 text-[12px] leading-relaxed text-gray-600 dark:text-gray-300">
                            {current.detection || "No local detection description available."}
                          </p>
                        </section>
                      </div>

                      <section>
                        <div className="flex items-center gap-2">
                          <Network className="size-3.5 text-indigo-500 dark:text-indigo-300" />
                          <h3 className="text-[11px] font-semibold uppercase tracking-wider text-gray-600 dark:text-gray-300">
                            Mapped apps and processes
                          </h3>
                        </div>
                        <p className="mt-1 text-[10px] text-gray-500 dark:text-gray-400">
                          Every process whose events were mapped to {openId} in the current session.
                        </p>
                        {detail?.apps && detail.apps.length > 0 ? (
                          <div className="mt-3 overflow-x-auto rounded-2xl border border-slate-200/80 dark:border-white/10">
                            <table className="min-w-full text-left text-[11px]">
                              <thead className="bg-slate-50/80 text-[9px] uppercase tracking-wider text-gray-500 dark:bg-white/[0.04] dark:text-gray-400">
                                <tr>
                                  <th className="px-3 py-2 font-semibold">App / process</th>
                                  <th className="px-3 py-2 font-semibold">Events</th>
                                  <th className="px-3 py-2 font-semibold">Alerts</th>
                                  <th className="px-3 py-2 font-semibold">Hosts</th>
                                  <th className="px-3 py-2 font-semibold">Syscalls</th>
                                  <th className="px-3 py-2 font-semibold">Last seen</th>
                                </tr>
                              </thead>
                              <tbody>
                                {detail.apps.map((app) => (
                                  <tr
                                    key={app.name}
                                    className="border-t border-slate-100 text-gray-700 dark:border-white/5 dark:text-gray-200"
                                  >
                                    <td className="whitespace-nowrap px-3 py-2 font-mono font-semibold text-gray-900 dark:text-gray-50">
                                      {app.name}
                                    </td>
                                    <td className="px-3 py-2 font-mono">{app.events}</td>
                                    <td className="px-3 py-2 font-mono">{app.alerts}</td>
                                    <td className="px-3 py-2">
                                      <div className="flex flex-wrap gap-1">
                                        {app.hosts.map((h) => (
                                          <span
                                            key={h}
                                            className="rounded-md bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] text-gray-600 dark:bg-white/10 dark:text-gray-300"
                                          >
                                            {h}
                                          </span>
                                        ))}
                                      </div>
                                    </td>
                                    <td className="px-3 py-2">
                                      <div className="flex flex-wrap gap-1">
                                        {Object.entries(app.syscalls).map(([name, count]) => (
                                          <span
                                            key={name}
                                            className="rounded-md bg-indigo-50 px-1.5 py-0.5 font-mono text-[10px] text-indigo-700 dark:bg-indigo-500/10 dark:text-indigo-300"
                                          >
                                            {name} ×{count}
                                          </span>
                                        ))}
                                      </div>
                                    </td>
                                    <td className="whitespace-nowrap px-3 py-2 font-mono text-gray-500 dark:text-gray-400">
                                      {app.last_seen ? formatDateTime(app.last_seen) : "-"}
                                    </td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        ) : (
                          <div className="mt-3 flex items-start gap-2 rounded-2xl border border-dashed border-slate-300/80 bg-white/40 px-4 py-4 text-[11px] leading-relaxed text-gray-500 dark:border-white/10 dark:bg-white/[0.02] dark:text-gray-400">
                            <ShieldAlert className="mt-0.5 size-4 shrink-0 text-indigo-400" />
                            {loading
                              ? "Loading mapped apps and processes…"
                              : "No apps or processes are mapped to this technique yet. Run a scenario or a custom simulation step to create mapped events."}
                          </div>
                        )}
                      </section>

                      {detail?.recent_events && detail.recent_events.length > 0 && (
                        <section>
                          <h3 className="text-[11px] font-semibold uppercase tracking-wider text-gray-600 dark:text-gray-300">
                            Recent mapped events
                          </h3>
                          <ul className="mt-2 divide-y divide-slate-100 overflow-hidden rounded-2xl border border-slate-200/80 dark:divide-white/5 dark:border-white/10">
                            {detail.recent_events.slice(0, 10).map((ev, i) => (
                              <li
                                key={`${ev.ts}-${ev.process}-${i}`}
                                className="flex flex-wrap items-center gap-x-3 gap-y-1 bg-white/60 px-3 py-2 text-[10px] text-gray-600 dark:bg-white/[0.02] dark:text-gray-300"
                              >
                                <span className="font-mono text-gray-400 dark:text-gray-500">
                                  {formatDateTime(ev.ts)}
                                </span>
                                <span className="font-mono font-semibold text-gray-800 dark:text-gray-100">
                                  {ev.process}
                                </span>
                                <span className="font-mono">{ev.event_name}</span>
                                <span className="text-gray-400 dark:text-gray-500">{ev.host}</span>
                                <span className="ml-auto inline-flex items-center gap-1.5">
                                  {ev.alerted ? (
                                    <Badge variant="error">{ev.severity || "Alert"}</Badge>
                                  ) : (
                                    <Badge variant="success">Clean</Badge>
                                  )}
                                  {typeof ev.risk_score === "number" && (
                                    <span className="font-mono text-gray-500 dark:text-gray-400">
                                      risk {ev.risk_score}/100
                                    </span>
                                  )}
                                </span>
                              </li>
                            ))}
                          </ul>
                        </section>
                      )}
                    </>
                  ) : (
                    <div className="space-y-2">
                      <div className="h-4 w-2/3 animate-pulse rounded bg-gray-200/80 dark:bg-gray-800" />
                      <div className="h-24 animate-pulse rounded-2xl bg-gray-100/80 dark:bg-gray-900" />
                    </div>
                  )}
                </div>
              </div>
            </div>,
            document.body,
          )
        : null}
    </MitreContext.Provider>
  );
}

export function useMitre(): MitreContextValue {
  const ctx = useContext(MitreContext);
  if (!ctx) {
    throw new Error("useMitre must be used inside MitreCatalogProvider");
  }
  return ctx;
}

export function MitreIdButton({
  id,
  name,
  showName = true,
  className,
}: {
  id?: string | null;
  name?: string | null;
  showName?: boolean;
  className?: string;
}) {
  const { getTechnique, openTechnique } = useMitre();
  const clean = cleanId(id);
  if (!clean) return <span className="text-gray-400">-</span>;
  const catalogItem = getTechnique(clean);
  const fullName = catalogItem?.name || name || "Unmapped Activity";
  return (
    <button
      type="button"
      onClick={(e) => {
        e.stopPropagation();
        openTechnique(clean);
      }}
      title={`${clean} — ${fullName}. Click for MITRE details and mapped apps.`}
      aria-label={`Open details for ${clean} ${fullName}`}
      className={cx(
        "inline-flex max-w-full flex-wrap items-center gap-x-1.5 gap-y-0.5 rounded-lg border border-indigo-200/80 bg-indigo-50/80 px-2 py-1 text-left text-[10px] leading-snug text-indigo-700 shadow-sm transition-all hover:-translate-y-px hover:border-indigo-400 hover:bg-indigo-100 hover:shadow-md focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500/50 dark:border-indigo-400/25 dark:bg-indigo-500/10 dark:text-indigo-300 dark:hover:border-indigo-400/50 dark:hover:bg-indigo-500/20",
        className,
      )}
    >
      <span className="shrink-0 font-mono font-bold">{clean}</span>
      {showName && (
        <span className="font-sans font-medium text-gray-700 dark:text-gray-200">{fullName}</span>
      )}
    </button>
  );
}
