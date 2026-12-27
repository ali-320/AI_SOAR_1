"use client";

import { Ban, FileText, Monitor, Ticket, XCircle } from "lucide-react";
import type { ReactNode } from "react";

import { Badge } from "@/components/ui/Badge";
import type { PlaybookDef, ResponseState } from "@/lib/api";
import { severityTone } from "@/lib/format";

function StateCard({
  icon,
  label,
  items,
  emptyText,
}: {
  icon: ReactNode;
  label: string;
  items: string[];
  emptyText: string;
}) {
  return (
    <div className="rounded-xl border border-slate-200/70 bg-white/60 p-4 backdrop-blur-sm dark:border-white/10 dark:bg-white/[0.03]">
      <div className="flex items-center justify-between gap-2">
        <span className="inline-flex items-center gap-2 text-[11px] font-semibold text-gray-700 dark:text-gray-200">
          <span className="inline-flex size-6 items-center justify-center rounded-lg bg-gradient-to-br from-indigo-500 to-violet-600 text-white shadow-sm shadow-indigo-500/30">
            {icon}
          </span>
          {label}
        </span>
        <span className="rounded-md bg-white px-2 py-0.5 font-mono text-[10px] font-semibold text-indigo-700 ring-1 ring-indigo-500/20 dark:bg-gray-950 dark:text-indigo-300 dark:ring-indigo-400/25">
          {items.length}
        </span>
      </div>
      {items.length ? (
        <div className="mt-3 flex flex-wrap gap-1.5">
          {items.map((item, i) => (
            <span
              key={`${item}-${i}`}
              className="max-w-full truncate rounded-md bg-white px-1.5 py-0.5 font-mono text-[10px] text-gray-700 ring-1 ring-gray-200 dark:bg-gray-950 dark:text-gray-200 dark:ring-gray-800"
              title={item}
            >
              {item}
            </span>
          ))}
        </div>
      ) : (
        <p className="mt-3 text-[11px] text-gray-400 dark:text-gray-500">{emptyText}</p>
      )}
    </div>
  );
}

export default function ResponsePanel({
  playbooks,
  state,
}: {
  playbooks: PlaybookDef[];
  state: ResponseState | null;
}) {
  return (
    <div className="space-y-6">
      <section className="card-surface p-5 sm:p-6">
        <div>
          <h2 className="flex items-center gap-2.5 text-base font-semibold text-gray-900 dark:text-gray-50">
            <span className="gradient-bar inline-block h-5 w-1.5 rounded-full" />
            Active Containment State
          </h2>
          <p className="mt-1.5 text-[11px] leading-relaxed text-gray-500 dark:text-gray-400">
            Response actions recorded by AI-SOAR in the current session. Dry-run mode keeps
            everything simulated and safe.
          </p>
        </div>
        <div className="mt-5 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <StateCard
            icon={<Ban className="size-3.5" />}
            label="Blocked IPs"
            items={(state?.blocked_ips || []).map((x) => String(x.ip))}
            emptyText="No blocked IPs."
          />
          <StateCard
            icon={<Monitor className="size-3.5" />}
            label="Isolated Hosts"
            items={(state?.isolated_hosts || []).map((x) => String(x.host))}
            emptyText="No isolated hosts."
          />
          <StateCard
            icon={<XCircle className="size-3.5" />}
            label="Terminated PIDs"
            items={(state?.terminated_pids || []).map((x) => `${x.host}:${x.pid}`)}
            emptyText="No terminated processes."
          />
          <StateCard
            icon={<Ticket className="size-3.5" />}
            label="Tickets"
            items={(state?.tickets || []).map((x) => String(x.ticket_id))}
            emptyText="No open tickets."
          />
        </div>
      </section>

      <section className="card-surface overflow-hidden">
        <div className="border-b border-slate-200/70 p-5 dark:border-white/10 sm:p-6">
          <h2 className="flex items-center gap-2.5 text-base font-semibold text-gray-900 dark:text-gray-50">
            <span className="gradient-bar inline-block h-5 w-1.5 rounded-full" />
            Loaded Response Playbooks
          </h2>
          <p className="mt-1.5 text-[11px] leading-relaxed text-gray-500 dark:text-gray-400">
            YAML playbooks matched to alerts by severity and MITRE technique. Steps marked HITL
            need human approval.
          </p>
        </div>
        {!playbooks.length ? (
          <p className="px-4 py-6 text-xs text-gray-500 dark:text-gray-400">
            No playbooks loaded.
          </p>
        ) : (
          <div className="scrollbar-thin overflow-x-auto">
            <table className="w-full text-left text-[11px] [&_td]:py-3 [&_th]:py-3">
              <thead className="bg-white/70 text-[10px] uppercase tracking-wider text-gray-500 dark:bg-gray-900/70 dark:text-gray-400">
                <tr>
                  <th className="px-4 py-2 font-semibold">ID / Name</th>
                  <th className="px-3 py-2 font-semibold">Min severity</th>
                  <th className="px-3 py-2 font-semibold">MITRE techniques</th>
                  <th className="px-3 py-2 font-semibold">Steps</th>
                </tr>
              </thead>
              <tbody>
                {playbooks.map((pb) => (
                  <tr key={pb.id} className="border-t border-gray-100 align-top dark:border-gray-800">
                    <td className="px-4 py-2">
                      <div className="font-mono font-medium text-gray-800 dark:text-gray-100">
                        {pb.id}
                      </div>
                      <div className="text-gray-500 dark:text-gray-400">{pb.name}</div>
                      {!pb.enabled && (
                        <Badge variant="neutral" className="mt-1">
                          disabled
                        </Badge>
                      )}
                    </td>
                    <td className="px-3 py-2">
                      <Badge variant={severityTone(pb.min_severity)}>{pb.min_severity}</Badge>
                    </td>
                    <td className="px-3 py-2 font-mono text-gray-600 dark:text-gray-300">
                      {(pb.mitre_techniques || []).join(", ") || "-"}
                    </td>
                    <td className="px-3 py-2">
                      <div className="flex flex-wrap gap-1">
                        {(pb.steps || []).map((s, i) => (
                          <span
                            key={`${s.action}-${i}`}
                            className="inline-flex items-center gap-1 rounded-md bg-gray-100 px-1.5 py-0.5 font-mono text-[10px] text-gray-700 dark:bg-gray-800 dark:text-gray-200"
                          >
                            <FileText className="size-3 text-gray-400" />
                            {s.action}
                            {s.require_approval && (
                              <span className="rounded bg-amber-100 px-1 text-[9px] font-semibold text-amber-700 dark:bg-amber-500/15 dark:text-amber-300">
                                HITL
                              </span>
                            )}
                          </span>
                        ))}
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
