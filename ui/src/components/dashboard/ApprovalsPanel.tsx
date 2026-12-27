"use client";

import { Check, ShieldAlert, X } from "lucide-react";

import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import type { ApprovalRecord } from "@/lib/api";
import { formatDateTime, severityTone } from "@/lib/format";

export default function ApprovalsPanel({
  approvals,
  busyId,
  onDecide,
}: {
  approvals: ApprovalRecord[];
  busyId: string | null;
  onDecide: (id: string, approve: boolean) => void;
}) {
  const pending = approvals.filter((a) => a.status === "PENDING");
  const decided = approvals.filter((a) => a.status !== "PENDING");

  return (
    <div className="space-y-6">
      <section className="card-surface p-5 sm:p-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-base font-semibold text-gray-900 dark:text-gray-50">
              Human-in-the-Loop Approval Queue
            </h2>
            <p className="mt-1.5 text-[11px] leading-relaxed text-gray-500 dark:text-gray-400">
              Destructive response actions wait for your approval. AI-SOAR does not run them
              automatically.
            </p>
          </div>
          <Badge variant={pending.length ? "warning" : "success"}>
            {pending.length} pending
          </Badge>
        </div>

        {!pending.length ? (
          <div className="mt-5 flex flex-col items-center justify-center gap-2.5 rounded-xl border border-dashed border-slate-300/80 bg-white/40 px-4 py-12 text-center text-xs text-gray-500 dark:border-white/10 dark:bg-white/[0.02] dark:text-gray-400">
            <ShieldAlert className="size-5 text-gray-400" />
            No approvals are waiting. Run a simulation that triggers a playbook to queue one.
          </div>
        ) : (
          <ul className="mt-5 space-y-3">
            {pending.map((a) => {
              const busy = busyId === a.approval_id;
              return (
                <li
                  key={a.approval_id}
                  className="rounded-xl border border-amber-200/80 bg-gradient-to-br from-amber-50/80 to-orange-50/40 p-4 dark:border-amber-500/30 dark:from-amber-500/10 dark:to-orange-500/5"
                >
                  <div className="flex flex-wrap items-start justify-between gap-4">
                    <div className="min-w-0 space-y-1.5">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="font-mono text-xs font-semibold text-gray-900 dark:text-gray-50">
                          {a.action}
                        </span>
                        <Badge variant={severityTone(a.alert?.severity)}>
                          {a.alert?.severity || "UNKNOWN"}
                        </Badge>
                        <span className="text-[10px] text-gray-500 dark:text-gray-400">
                          {a.approval_id}
                        </span>
                      </div>
                      <div className="text-[11px] text-gray-600 dark:text-gray-300">
                        {a.alert?.host || "unknown host"} · PID {a.alert?.pid ?? "-"} · {a.alert?.process_name || "-"} ·{" "}
                        <span className="font-mono">{a.alert?.event_name || "-"}</span>
                      </div>
                      <div className="text-[11px] text-gray-500 dark:text-gray-400">
                        {a.alert?.primary_technique || "-"} — {a.alert?.primary_technique_name || "No technique"}
                      </div>
                      <div className="text-[10px] text-gray-500 dark:text-gray-400">
                        Playbook: <span className="font-mono">{a.playbook_id}</span> · Alert:{" "}
                        <span className="font-mono">{a.alert_id}</span> · Queued{" "}
                        {formatDateTime(a.created_at)}
                      </div>
                      {a.params && Object.keys(a.params).length > 0 && (
                        <div className="text-[10px] text-gray-500 dark:text-gray-400">
                          Parameters:{" "}
                          <span className="font-mono">
                            {JSON.stringify(a.params)}
                          </span>
                        </div>
                      )}
                    </div>
                    <div className="flex shrink-0 items-center gap-1.5">
                      <Button
                        type="button"
                        variant="primary"
                        className="h-8 px-2.5 text-xs"
                        isLoading={busy}
                        loadingText="Saving…"
                        onClick={() => onDecide(a.approval_id, true)}
                      >
                        <Check className="mr-1 size-3.5" />
                        Approve
                      </Button>
                      <Button
                        type="button"
                        variant="destructive"
                        className="h-8 px-2.5 text-xs"
                        disabled={busy}
                        onClick={() => onDecide(a.approval_id, false)}
                      >
                        <X className="mr-1 size-3.5" />
                        Reject
                      </Button>
                    </div>
                  </div>
                </li>
              );
            })}
          </ul>
        )}
      </section>

      {decided.length > 0 && (
        <section className="card-surface overflow-hidden">
          <div className="border-b border-slate-200/70 p-5 dark:border-white/10 sm:p-6">
            <h2 className="text-base font-semibold text-gray-900 dark:text-gray-50">
              Recent Decisions
            </h2>
          </div>
          <div className="scrollbar-thin overflow-x-auto">
            <table className="w-full text-left text-[11px] [&_td]:py-3 [&_th]:py-3">
              <thead className="bg-gray-50 text-[10px] uppercase tracking-wide text-gray-500 dark:bg-gray-900 dark:text-gray-400">
                <tr>
                  <th className="px-4 py-2 font-semibold">Approval ID</th>
                  <th className="px-3 py-2 font-semibold">Action</th>
                  <th className="px-3 py-2 font-semibold">Host / PID</th>
                  <th className="px-3 py-2 font-semibold">Status</th>
                  <th className="px-3 py-2 font-semibold">Decided by</th>
                  <th className="px-3 py-2 font-semibold">Note</th>
                </tr>
              </thead>
              <tbody>
                {decided.map((a) => (
                  <tr
                    key={a.approval_id}
                    className="border-t border-gray-100 dark:border-gray-800"
                  >
                    <td className="px-4 py-2 font-mono text-gray-600 dark:text-gray-300">
                      {a.approval_id}
                    </td>
                    <td className="px-3 py-2 font-mono text-gray-800 dark:text-gray-100">
                      {a.action}
                    </td>
                    <td className="px-3 py-2 text-gray-600 dark:text-gray-300">
                      {a.alert?.host || "-"} (PID {a.alert?.pid ?? "-"})
                    </td>
                    <td className="px-3 py-2">
                      <Badge variant={a.status === "APPROVED" ? "success" : "error"}>
                        {a.status}
                      </Badge>
                    </td>
                    <td className="px-3 py-2 text-gray-600 dark:text-gray-300">
                      {a.decided_by || "-"}
                    </td>
                    <td className="px-3 py-2 text-gray-500 dark:text-gray-400">
                      {a.decision_note || "-"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}
