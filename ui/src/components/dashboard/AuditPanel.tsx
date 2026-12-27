"use client";

import { AlertTriangle, CheckCircle2, RefreshCw, ShieldCheck } from "lucide-react";

import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import type { AuditIntegrity, AuditRecord } from "@/lib/api";
import { formatDateTime } from "@/lib/format";

export default function AuditPanel({
  audit,
  integrity,
  verification,
  verifying,
  onVerify,
}: {
  audit: AuditRecord[];
  integrity?: AuditIntegrity;
  verification: AuditIntegrity | null;
  verifying: boolean;
  onVerify: () => void;
}) {
  const status = verification || integrity;
  const valid = status?.valid ?? true;

  return (
    <div className="space-y-6">
      <section className="card-surface p-5 sm:p-6">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <h2 className="flex items-center gap-2.5 text-base font-semibold text-gray-900 dark:text-gray-50">
              <span className="inline-flex size-7 items-center justify-center rounded-lg bg-gradient-to-br from-indigo-500 to-violet-600 text-white shadow-sm shadow-indigo-500/30">
                <ShieldCheck className="size-4" />
              </span>
              Append-Only SHA-256 Hash-Chained Audit Log
            </h2>
            <p className="mt-1.5 text-[11px] leading-relaxed text-gray-500 dark:text-gray-400">
              Each record hashes the record before it. Any change breaks the chain.
            </p>
          </div>
          <Button
            type="button"
            variant="secondary"
            className="h-8 px-2.5 text-xs"
            isLoading={verifying}
            loadingText="Verifying…"
            onClick={onVerify}
          >
            <RefreshCw className="mr-1 size-3.5" />
            Verify chain integrity
          </Button>
        </div>

        <div
          className={
            valid
              ? "mt-4 flex items-start gap-2.5 rounded-xl border border-emerald-200 bg-emerald-50/80 px-4 py-3 text-[11px] font-medium text-emerald-700 dark:border-emerald-500/30 dark:bg-emerald-500/10 dark:text-emerald-300"
              : "mt-4 flex items-start gap-2.5 rounded-xl border border-red-200 bg-red-50/80 px-4 py-3 text-[11px] font-medium text-red-700 dark:border-red-500/30 dark:bg-red-500/10 dark:text-red-300"
          }
        >
          {valid ? (
            <CheckCircle2 className="mt-0.5 size-3.5 shrink-0" />
          ) : (
            <AlertTriangle className="mt-0.5 size-3.5 shrink-0" />
          )}
          {valid ? (
            <span>
              Chain intact. {verification ? "Verified now" : "Last check"}:{" "}
              {status?.total_records ?? audit.length} record(s) checked
              {status?.checked_records !== undefined
                ? ` (${status.checked_records} scanned)`
                : ""}
              {status?.head_hash ? (
                <>
                  . Head hash:{" "}
                  <span className="font-mono">{status.head_hash.slice(0, 24)}…</span>
                </>
              ) : null}
            </span>
          ) : (
            <span>
              Tampering detected at record #{status?.broken_at_id ?? "?"}:{" "}
              {status?.reason || "hash mismatch"}
            </span>
          )}
        </div>
      </section>

      <section className="card-surface overflow-hidden">
        <div className="border-b border-slate-200/70 p-5 dark:border-white/10 sm:p-6">
          <h2 className="flex items-center gap-2.5 text-base font-semibold text-gray-900 dark:text-gray-50">
            <span className="gradient-bar inline-block h-5 w-1.5 rounded-full" />
            Recent Audit Records
          </h2>
        </div>
        {!audit.length ? (
          <p className="px-4 py-6 text-xs text-gray-500 dark:text-gray-400">
            No audit records yet.
          </p>
        ) : (
          <div className="scrollbar-thin max-h-[560px] overflow-auto">
            <table className="w-full text-left text-[11px] [&_td]:py-3 [&_th]:py-3">
              <thead className="sticky top-0 bg-white/80 text-[10px] uppercase tracking-wider text-gray-500 backdrop-blur-md dark:bg-gray-900/80 dark:text-gray-400">
                <tr>
                  <th className="px-4 py-2 font-semibold">ID</th>
                  <th className="px-3 py-2 font-semibold">Time</th>
                  <th className="px-3 py-2 font-semibold">Actor</th>
                  <th className="px-3 py-2 font-semibold">Event type</th>
                  <th className="px-3 py-2 font-semibold">Entity</th>
                  <th className="px-3 py-2 font-semibold">Record hash</th>
                </tr>
              </thead>
              <tbody>
                {audit.map((r) => (
                  <tr key={r.id} className="border-t border-gray-100 dark:border-gray-800">
                    <td className="px-4 py-2 font-mono text-gray-500 dark:text-gray-400">{r.id}</td>
                    <td className="px-3 py-2 font-mono text-gray-600 dark:text-gray-300">
                      {formatDateTime(r.ts)}
                    </td>
                    <td className="px-3 py-2 font-mono text-gray-600 dark:text-gray-300">
                      {r.actor}
                    </td>
                    <td className="px-3 py-2">
                      <Badge variant="neutral">{r.event_type}</Badge>
                    </td>
                    <td className="px-3 py-2 max-w-[180px] truncate font-mono text-gray-600 dark:text-gray-300" title={r.entity_id}>
                      {r.entity_id}
                    </td>
                    <td className="px-3 py-2 font-mono text-gray-500 dark:text-gray-400" title={r.record_hash}>
                      {r.record_hash.slice(0, 16)}…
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
