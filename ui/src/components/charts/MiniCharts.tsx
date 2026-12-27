"use client";

import type { ReactNode } from "react";

import { ProgressBar } from "@/components/ui/ProgressBar";
import { cx } from "@/lib/utils";

export interface BarDatum {
  label: string;
  value: number;
  color?: string;
  hint?: string;
}

export function BarList({
  data,
  suffix = "",
  emptyText = "No data yet.",
  colorful = true,
}: {
  data: BarDatum[];
  suffix?: string;
  emptyText?: string;
  colorful?: boolean;
}) {
  const rows = data.filter((d) => d.value > 0 || d.label);
  const max = Math.max(1, ...rows.map((d) => d.value));
  if (!rows.length) {
    return <p className="text-xs text-gray-500 dark:text-gray-400">{emptyText}</p>;
  }
  return (
    <div className="space-y-1.5">
      {rows.map((d, i) => {
        const pct = Math.max(2, Math.round((d.value / max) * 100));
        const color = d.color || (colorful ? "#6366f1" : "#94a3b8");
        return (
          <div key={`${d.label}-${i}`} title={d.hint || `${d.label}: ${d.value}${suffix}`}>
            <div className="mb-0.5 flex items-center justify-between gap-2 text-[11px]">
              <span className="truncate font-medium text-gray-700 dark:text-gray-200">{d.label}</span>
              <span className="shrink-0 font-mono text-gray-500 dark:text-gray-400">
                {d.value}
                {suffix}
              </span>
            </div>
            <div className="h-1.5 w-full overflow-hidden rounded-full bg-gray-100 dark:bg-gray-800">
              <div
                className="h-full rounded-full transition-all duration-500"
                style={{ width: `${pct}%`, backgroundColor: color }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}

export interface ColumnDatum {
  label: string;
  value: number;
  secondary?: number;
  color?: string;
  hint?: string;
}

export function ColumnChart({
  data,
  height = 96,
  color = "#6366f1",
  secondaryColor = "#ef4444",
  emptyText = "No activity yet.",
  showLegend = false,
}: {
  data: ColumnDatum[];
  height?: number;
  color?: string;
  secondaryColor?: string;
  emptyText?: string;
  showLegend?: boolean;
}) {
  if (!data.length) {
    return <p className="text-xs text-gray-500 dark:text-gray-400">{emptyText}</p>;
  }
  const max = Math.max(1, ...data.map((d) => Math.max(d.value, d.secondary || 0)));
  return (
    <div>
      <div className="flex items-end gap-1" style={{ height }}>
        {data.map((d, i) => {
          const primaryH = Math.max(3, Math.round((d.value / max) * height));
          const secondaryH = d.secondary ? Math.max(2, Math.round((d.secondary / max) * height)) : 0;
          return (
            <div
              key={`${d.label}-${i}`}
              className="group relative flex h-full flex-1 items-end justify-center"
              title={d.hint || `${d.label}: ${d.value}`}
            >
              <div
                className="w-full max-w-[26px] rounded-t-sm opacity-85 transition-opacity group-hover:opacity-100"
                style={{ height: primaryH, backgroundColor: d.color || color }}
              />
              {d.secondary ? (
                <div
                  className="absolute bottom-0 w-full max-w-[26px] rounded-t-sm"
                  style={{ height: secondaryH, backgroundColor: secondaryColor, opacity: 0.85 }}
                />
              ) : null}
            </div>
          );
        })}
      </div>
      <div className="mt-1 flex justify-between text-[10px] text-gray-400 dark:text-gray-500">
        <span>{data[0]?.label}</span>
        <span>{data[data.length - 1]?.label}</span>
      </div>
      {showLegend && (
        <div className="mt-2 flex items-center gap-3 text-[10px] text-gray-500 dark:text-gray-400">
          <span className="inline-flex items-center gap-1">
            <span className="size-2 rounded-sm" style={{ backgroundColor: color }} /> Events
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="size-2 rounded-sm" style={{ backgroundColor: secondaryColor }} /> Alerts
          </span>
        </div>
      )}
    </div>
  );
}

export function GaugeRow({
  label,
  value,
  detail,
  variant = "default",
}: {
  label: string;
  value: number | null | undefined;
  detail?: string;
  variant?: "default" | "success" | "warning" | "error" | "neutral";
}) {
  const pct = value === null || value === undefined ? 0 : Math.max(0, Math.min(100, value));
  return (
    <div>
      <div className="mb-1 flex items-center justify-between text-[11px]">
        <span className="font-medium text-gray-600 dark:text-gray-300">{label}</span>
        <span className="font-mono text-gray-700 dark:text-gray-200">
          {value === null || value === undefined ? "-" : `${pct.toFixed(1)}%`}
          {detail ? <span className="ml-1 text-gray-400">({detail})</span> : null}
        </span>
      </div>
      <ProgressBar value={pct} variant={variant} showAnimation />
    </div>
  );
}

export function KeyValueGrid({
  rows,
  columns = 2,
}: {
  rows: Array<{ label: string; value: ReactNode }>;
  columns?: 1 | 2;
}) {
  return (
    <dl className={cx("grid gap-1.5", columns === 2 ? "grid-cols-2" : "grid-cols-1")}>
      {rows.map((r) => (
        <div
          key={r.label}
          className="min-w-0 rounded-lg border border-gray-100 bg-gray-50/80 px-2 py-1.5 dark:border-gray-800 dark:bg-gray-900/60"
        >
          <dt className="truncate text-[10px] font-medium uppercase tracking-wide text-gray-400 dark:text-gray-500">
            {r.label}
          </dt>
          <dd className="truncate text-[11px] font-semibold text-gray-800 dark:text-gray-100">
            {r.value}
          </dd>
        </div>
      ))}
    </dl>
  );
}

export function ChipList({
  items,
  emptyText = "None",
  tone = "neutral",
}: {
  items: string[];
  emptyText?: string;
  tone?: "neutral" | "danger" | "info";
}) {
  if (!items.length) {
    return <span className="text-[11px] text-gray-400 dark:text-gray-500">{emptyText}</span>;
  }
  return (
    <div className="flex flex-wrap gap-1">
      {items.map((item, i) => (
        <span
          key={`${item}-${i}`}
          className={cx(
            "max-w-full truncate rounded-md px-1.5 py-0.5 font-mono text-[10px] font-medium",
            tone === "danger"
              ? "bg-red-50 text-red-700 dark:bg-red-500/10 dark:text-red-300"
              : tone === "info"
                ? "bg-indigo-50 text-indigo-700 dark:bg-indigo-500/10 dark:text-indigo-300"
                : "bg-gray-100 text-gray-700 dark:bg-gray-800 dark:text-gray-300",
          )}
          title={item}
        >
          {item}
        </span>
      ))}
    </div>
  );
}

export function SectionTitle({ children }: { children: ReactNode }) {
  return (
    <h4 className="text-[10px] font-semibold uppercase tracking-wider text-gray-400 dark:text-gray-500">
      {children}
    </h4>
  );
}
