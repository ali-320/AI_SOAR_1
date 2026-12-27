"use client";

import { Brain, CheckCircle2, Image as ImageIcon } from "lucide-react";

import { Badge } from "@/components/ui/Badge";
import type { EvaluationResult, LlmBenchmark, Metrics } from "@/lib/api";
import { formatScore } from "@/lib/format";

const CHART_FILES: Array<{ file: string; label: string }> = [
  { file: "model_comparison.png", label: "Detection model comparison" },
  { file: "confusion_matrix_hybrid.png", label: "Hybrid ensemble confusion matrix" },
  { file: "soar_operational_summary.png", label: "SOAR operational KPIs" },
];

export default function ModelsPanel({
  results,
  llmBenchmark,
  metrics,
}: {
  results: EvaluationResult | null;
  llmBenchmark: LlmBenchmark | null;
  metrics: Metrics | null;
}) {
  const comparison = results?.detection_comparison_on_test_evil || {};
  const models = Object.entries(comparison);

  return (
    <div className="space-y-6">
      <section className="card-surface overflow-hidden">
        <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-200/70 p-5 dark:border-white/10 sm:p-6">
          <div>
            <h2 className="flex items-center gap-2.5 text-base font-semibold text-gray-900 dark:text-gray-50">
              <span className="gradient-bar inline-block h-5 w-1.5 rounded-full" />
              Saved Benchmark Results
            </h2>
            <p className="mt-1.5 text-[11px] leading-relaxed text-gray-500 dark:text-gray-400">
              Ground-truth evaluation from{" "}
              <span className="font-mono">results/evaluation_report.json</span>.
            </p>
          </div>
          {results?.generated_at_utc && (
            <Badge variant="neutral">Generated {results.generated_at_utc}</Badge>
          )}
        </div>
        {!models.length ? (
          <p className="px-4 py-6 text-xs text-gray-500 dark:text-gray-400">
            No saved results yet. Run <span className="font-mono">python soar/evaluate_soar.py</span>{" "}
            to generate the benchmark.
          </p>
        ) : (
          <div className="scrollbar-thin overflow-x-auto">
            <table className="w-full text-left text-[11px] [&_td]:py-3 [&_th]:py-3">
              <thead className="bg-white/70 text-[10px] uppercase tracking-wider text-gray-500 dark:bg-gray-900/70 dark:text-gray-400">
                <tr>
                  <th className="px-4 font-semibold">Model</th>
                  <th className="px-3 py-2 font-semibold">Accuracy</th>
                  <th className="px-3 py-2 font-semibold">Precision</th>
                  <th className="px-3 py-2 font-semibold">Recall</th>
                  <th className="px-3 py-2 font-semibold">F1</th>
                  <th className="px-3 py-2 font-semibold">ROC-AUC</th>
                  <th className="px-3 py-2 font-semibold">PR-AUC</th>
                  <th className="px-3 py-2 font-semibold">FPR</th>
                </tr>
              </thead>
              <tbody>
                {models.map(([name, v]) => (
                  <tr key={name} className="border-t border-gray-100 dark:border-gray-800">
                    <td className="px-4 py-2 font-mono font-medium text-gray-800 dark:text-gray-100">
                      {name}
                    </td>
                    <td className="px-3 py-2 text-gray-600 dark:text-gray-300">
                      {formatScore(v.accuracy)}
                    </td>
                    <td className="px-3 py-2 text-gray-600 dark:text-gray-300">
                      {formatScore(v.precision)}
                    </td>
                    <td className="px-3 py-2 text-gray-600 dark:text-gray-300">
                      {formatScore(v.recall)}
                    </td>
                    <td className="px-3 py-2 font-semibold text-gray-800 dark:text-gray-100">
                      {formatScore(v.f1)}
                    </td>
                    <td className="px-3 py-2 text-gray-600 dark:text-gray-300">
                      {v.roc_auc === null || v.roc_auc === undefined ? "N/A" : formatScore(v.roc_auc)}
                    </td>
                    <td className="px-3 py-2 text-gray-600 dark:text-gray-300">
                      {v.pr_auc === null || v.pr_auc === undefined ? "N/A" : formatScore(v.pr_auc)}
                    </td>
                    <td className="px-3 py-2 text-gray-600 dark:text-gray-300">
                      {formatScore(v.fpr)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <section className="card-surface p-5 sm:p-6">
        <h2 className="flex items-center gap-2.5 text-base font-semibold text-gray-900 dark:text-gray-50">
          <span className="inline-flex size-7 items-center justify-center rounded-lg bg-gradient-to-br from-indigo-500 to-violet-600 text-white shadow-sm shadow-indigo-500/30">
            <ImageIcon className="size-4" />
          </span>
          Benchmark Visualizations
        </h2>
        <div className="mt-5 grid gap-4 lg:grid-cols-3">
          {CHART_FILES.map((c) => (
            <figure
              key={c.file}
              className="overflow-hidden rounded-xl border border-slate-200/70 bg-white/60 dark:border-white/10 dark:bg-white/[0.03]"
            >
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={`/results/charts/${c.file}`}
                alt={c.label}
                loading="lazy"
                className="h-auto w-full object-cover"
              />
              <figcaption className="px-2.5 py-1.5 text-[10px] text-gray-500 dark:text-gray-400">
                {c.label}
              </figcaption>
            </figure>
          ))}
        </div>
      </section>

      <section className="card-surface p-5 sm:p-6">
        <h2 className="flex items-center gap-2.5 text-base font-semibold text-gray-900 dark:text-gray-50">
          <span className="inline-flex size-7 items-center justify-center rounded-lg bg-gradient-to-br from-violet-500 to-fuchsia-500 text-white shadow-sm shadow-violet-500/30">
            <Brain className="size-4" />
          </span>
          Local Open-Source LLM Benchmark
        </h2>
        {llmBenchmark?.model ? (
          <div className="mt-5 space-y-4">
            <div className="flex flex-wrap items-center gap-2 text-[11px] text-gray-600 dark:text-gray-300">
              <Badge variant="default">{llmBenchmark.model}</Badge>
              {llmBenchmark.runtime && <Badge variant="neutral">{llmBenchmark.runtime}</Badge>}
            </div>
            <dl className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
              {[
                { label: "Load time", value: llmBenchmark.load_time_s !== undefined ? `${llmBenchmark.load_time_s} s` : "-" },
                { label: "Avg latency", value: llmBenchmark.avg_latency_s !== undefined ? `${llmBenchmark.avg_latency_s} s / alert` : "-" },
                { label: "Valid JSON", value: String(llmBenchmark.valid_json_rate ?? "-") },
                { label: "Verdict accuracy", value: String(llmBenchmark.verdict_accuracy ?? "-") },
                { label: "MITRE mapping accuracy", value: String(llmBenchmark.mitre_mapping_accuracy ?? "-") },
              ].map((r) => (
                <div
                  key={r.label}
                  className="rounded-lg border border-gray-100 bg-gray-50/70 px-2.5 py-2 dark:border-gray-800 dark:bg-gray-900/50"
                >
                  <dt className="text-[9px] font-semibold uppercase tracking-wide text-gray-400 dark:text-gray-500">
                    {r.label}
                  </dt>
                  <dd className="mt-0.5 font-mono text-[11px] font-semibold text-gray-800 dark:text-gray-100">
                    {r.value}
                  </dd>
                </div>
              ))}
            </dl>
            <p className="rounded-lg border border-gray-100 bg-gray-50/70 px-3 py-2 text-[11px] leading-relaxed text-gray-600 dark:border-gray-800 dark:bg-gray-900/50 dark:text-gray-300">
              Small general LLMs can give wrong verdicts on raw alerts. AI-SOAR therefore uses the
              ML/DL detector and threat intelligence for detection and MITRE IDs. It uses the local
              LLM only for grounded analyst summaries.
            </p>
          </div>
        ) : (
          <p className="mt-2 text-xs text-gray-500 dark:text-gray-400">
            No local LLM benchmark file found.
          </p>
        )}
      </section>

      {metrics && (
        <section className="card-surface p-5 sm:p-6">
          <h2 className="flex items-center gap-2.5 text-base font-semibold text-gray-900 dark:text-gray-50">
            <span className="inline-flex size-7 items-center justify-center rounded-lg bg-gradient-to-br from-emerald-500 to-teal-500 text-white shadow-sm shadow-emerald-500/30">
              <CheckCircle2 className="size-4" />
            </span>
            Runtime Configuration
          </h2>
          <dl className="mt-5 grid grid-cols-2 gap-3 sm:grid-cols-4">
            {[
              { label: "Detector engine", value: metrics.detector_engine },
              { label: "LLM triage backend", value: metrics.llm_backend },
              { label: "Playbooks loaded", value: String(metrics.playbooks_loaded) },
              { label: "IOCs loaded", value: String(metrics.iocs_loaded) },
              { label: "Mode", value: metrics.dry_run ? "DRY_RUN (safe)" : "ENFORCE" },
              { label: "Ollama available", value: metrics.ollama_available ? "Yes" : "No" },
              { label: "Ollama model", value: metrics.ollama_model || "-" },
              {
                label: "Audit chain",
                value: metrics.audit_integrity.valid
                  ? `Valid (${metrics.audit_integrity.total_records} records)`
                  : "BROKEN",
              },
            ].map((r) => (
              <div
                key={r.label}
                className="rounded-lg border border-gray-100 bg-gray-50/70 px-2.5 py-2 dark:border-gray-800 dark:bg-gray-900/50"
              >
                <dt className="text-[9px] font-semibold uppercase tracking-wide text-gray-400 dark:text-gray-500">
                  {r.label}
                </dt>
                <dd className="mt-0.5 truncate text-[11px] font-semibold text-gray-800 dark:text-gray-100" title={r.value}>
                  {r.value}
                </dd>
              </div>
            ))}
          </dl>
        </section>
      )}
    </div>
  );
}
