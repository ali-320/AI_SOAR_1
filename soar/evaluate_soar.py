"""End-to-end AI-SOAR evaluation harness (ML Detection + SOAR Operational Metrics).

Exports reproducible presentation-ready artifacts directly into results/:
  - results/evaluation_report.json
  - results/evaluation_summary.md
  - results/model_comparison.csv
  - results/soar_operational_metrics.csv
  - results/charts/model_comparison.png
  - results/charts/confusion_matrix_hybrid.png
  - results/charts/soar_operational_summary.png

Runs completely locally on Python 3.11-3.13 with zero Docker / TensorFlow requirement.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Preprocessing.preprocessor import parse_beth_csv_row
from soar import config
from soar.detector import LocalHybridDetector, extract_matrix
from soar.pipeline import AISOARPipeline


def _load_csv_as_events(csv_path: Path) -> tuple[list[dict], np.ndarray, np.ndarray]:
    df = pd.read_csv(csv_path).fillna("")
    events = [parse_beth_csv_row(r) for r in df.to_dict(orient="records")]
    y_evil = np.array([1 if e["details"]["evil"] else 0 for e in events], dtype=np.uint8)
    y_sus = np.array([1 if e["details"]["sus"] else 0 for e in events], dtype=np.uint8)
    return events, y_evil, y_sus


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    y_true = np.asarray(y_true, dtype=np.uint8)
    pos = int(y_true.sum())
    neg = len(y_true) - pos
    if pos == 0 or neg == 0:
        return None
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    sorted_scores = y_score[order]
    i = 0
    while i < len(sorted_scores):
        j = i + 1
        while j < len(sorted_scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    sum_pos_ranks = ranks[y_true == 1].sum()
    return float((sum_pos_ranks - pos * (pos + 1) / 2.0) / (pos * neg))


def _pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    y_true = np.asarray(y_true, dtype=np.uint8)
    pos = int(y_true.sum())
    if pos == 0 or pos == len(y_true):
        return None
    order = np.argsort(-y_score, kind="mergesort")
    yt = y_true[order]
    tp = np.cumsum(yt)
    fp = np.cumsum(1 - yt)
    precision = tp / np.maximum(1, tp + fp)
    return float((precision * yt).sum() / pos)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    yt = np.asarray(y_true, dtype=np.uint8)
    yp = (np.asarray(y_prob) >= threshold).astype(np.uint8)
    tp = int(((yt == 1) & (yp == 1)).sum())
    tn = int(((yt == 0) & (yp == 0)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    acc = (tp + tn) / max(1, len(yt))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-12, prec + rec) if (prec + rec) > 0 else 0.0
    fpr = fp / max(1, fp + tn)
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "roc_auc": round(a, 4) if (a := _roc_auc(yt, y_prob)) is not None else None,
        "pr_auc": round(p, 4) if (p := _pr_auc(yt, y_prob)) is not None else None,
        "fpr": round(fpr, 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def tune_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        m = compute_metrics(y_true, y_prob, threshold=float(t))
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_t = float(t)
    return best_t


def _save_csv_exports(report: dict, results_dir: Path) -> None:
    mc_path = results_dir / "model_comparison.csv"
    with open(mc_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "eval_target", "threshold", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "fpr", "tn", "fp", "fn", "tp"])
        for model_name, m in report["detection_comparison_on_test_evil"].items():
            cm = m["confusion_matrix"]
            writer.writerow([
                model_name, "evil", m["threshold"], m["accuracy"], m["precision"],
                m["recall"], m["f1"], m["roc_auc"], m["pr_auc"], m["fpr"],
                cm["tn"], cm["fp"], cm["fn"], cm["tp"],
            ])
        for model_name, m in report["detection_comparison_on_test_sus_or_evil"].items():
            cm = m["confusion_matrix"]
            writer.writerow([
                model_name, "sus_or_evil", m["threshold"], m["accuracy"], m["precision"],
                m["recall"], m["f1"], m["roc_auc"], m["pr_auc"], m["fpr"],
                cm["tn"], cm["fp"], cm["fn"], cm["tp"],
            ])

    soar = report["soar_operational_metrics"]
    soar_path = results_dir / "soar_operational_metrics.csv"
    with open(soar_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for key in [
            "events_processed",
            "total_alerts",
            "suppressed_alerts",
            "resolved_alerts",
            "awaiting_approval",
            "alert_compression_ratio",
            "evil_detection_rate",
            "evil_containment_rate",
            "clean_benign_fpr",
            "benign_alert_fpr_vs_evil",
            "false_positive_containment_rate_vs_evil",
            "mttd_ms",
            "mttr_ms",
            "blocked_ips_count",
            "isolated_hosts_count",
            "tickets_count",
            "pending_approvals_count",
            "playbooks_loaded",
            "iocs_loaded",
        ]:
            writer.writerow([key, soar.get(key)])
        writer.writerow(["audit_chain_valid", soar["audit_integrity"]["valid"]])
        writer.writerow(["audit_records_total", soar["audit_integrity"]["total_records"]])


def _save_charts(report: dict, charts_dir: Path) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []

    charts_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    plt.rcParams.update({
        "figure.facecolor": "#0f172a",
        "axes.facecolor": "#1e293b",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#e2e8f0",
        "text.color": "#e2e8f0",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
        "grid.color": "#334155",
    })

    # 1) Model Comparison Bar Chart (evil ground truth)
    comp = report["detection_comparison_on_test_evil"]
    labels = ["Naive\nBaseline", "Benign\nAnomaly", "Weighted\nMLP", "Hybrid\nEnsemble"]
    keys = ["naive_majority_baseline", "benign_anomaly_detector", "weighted_mlp_classifier", "improved_hybrid_ensemble"]
    metric_keys = [("accuracy", "Accuracy", "#38bdf8"), ("precision", "Precision", "#a78bfa"), ("recall", "Recall", "#34d399"), ("f1", "F1 Score", "#fbbf24")]

    x = np.arange(len(labels))
    w = 0.19
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    for i, (mk, mlabel, color) in enumerate(metric_keys):
        vals = [comp[k][mk] for k in keys]
        bars = ax.bar(x + (i - 1.5) * w, vals, w, label=mlabel, color=color, edgecolor="#0f172a")
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5, color="#e2e8f0")
    ax.set_ylim(0, 1.15)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Score")
    ax.set_title("AI-SOAR Detection Model Comparison (Test Split — 'evil' Ground Truth)", fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(loc="upper left", ncol=4, frameon=False)
    fig.tight_layout()
    p1 = charts_dir / "model_comparison.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(str(p1))

    # 2) Confusion Matrix Heatmap (Hybrid Ensemble, evil)
    cm = comp["improved_hybrid_ensemble"]["confusion_matrix"]
    mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=max(1, int(mat.max())))
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred: Benign (0)", "Pred: Evil (1)"])
    ax.set_yticklabels(["Actual: Benign (0)", "Actual: Evil (1)"])
    for r in range(2):
        for c in range(2):
            val = mat[r, c]
            txt_color = "#ffffff" if val > mat.max() * 0.5 else "#0f172a"
            ax.text(c, r, f"{val}", ha="center", va="center", fontsize=18, fontweight="bold", color=txt_color)
    ax.set_title("Hybrid Ensemble Confusion Matrix ('evil')", fontsize=12, fontweight="bold", pad=12)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    p2 = charts_dir / "confusion_matrix_hybrid.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    saved.append(str(p2))

    # 3) SOAR Operational KPIs
    s = report["soar_operational_metrics"]
    kpi_labels = ["Evil Detection\nRate", "Evil Containment\nRate", "Clean Benign\nFPR", "FP Containment\n(vs evil)"]
    kpi_vals = [
        s["evil_detection_rate"] * 100,
        s["evil_containment_rate"] * 100,
        s["clean_benign_fpr"] * 100,
        s["false_positive_containment_rate_vs_evil"] * 100,
    ]
    kpi_colors = ["#22c55e", "#38bdf8", "#f59e0b", "#f97316"]
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    bars = ax.bar(kpi_labels, kpi_vals, color=kpi_colors, width=0.55)
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 115)
    ax.set_ylabel("Percentage (%)")
    ax.set_title(
        f"SOAR Automation KPIs  |  Dedup: {s['alert_compression_ratio']}x  |  "
        f"MTTD: {s['mttd_ms']:.1f}ms  |  MTTR: {s['mttr_ms']:.1f}ms",
        fontsize=11, fontweight="bold", pad=12,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    fig.tight_layout()
    p3 = charts_dir / "soar_operational_summary.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(str(p3))

    return saved


def _save_markdown_summary(report: dict, results_dir: Path) -> None:
    s = report["soar_operational_metrics"]
    sp = report["splits"]
    md = [
        "# AI-SOAR Evaluation Summary & Benchmark Results",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Dataset Directory:** `{report['dataset_dir']}`",
        f"- **Splits:** Train `{sp['train']['rows']}` rows (`evil={sp['train']['evil_pos']}`, `sus={sp['train']['sus_pos']}`), "
        f"Val `{sp['val']['rows']}` rows (`evil={sp['val']['evil_pos']}`, `sus={sp['val']['sus_pos']}`), "
        f"Test `{sp['test']['rows']}` rows (`evil={sp['test']['evil_pos']}`, `sus={sp['test']['sus_pos']}`)",
        "",
        "> **Note:** When run against `Preprocessing/archive_sample/`, these metrics validate the complete",
        "> end-to-end local AI-SOAR system under BETH's extreme class-shift (mostly benign train → attack-heavy test).",
        "> Re-run `python soar/evaluate_soar.py --data-dir ./Preprocessing/archive` after downloading the full Kaggle BETH dataset",
        "> to replace these numbers with real-world dataset scores.",
        "",
        "## 1. ML Detection Model Comparison (Test Split — `evil` Ground Truth)",
        "",
        "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | TN / FP / FN / TP |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, m in report["detection_comparison_on_test_evil"].items():
        cm = m["confusion_matrix"]
        md.append(
            f"| `{name}` | {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | "
            f"{m['f1']:.4f} | {m['roc_auc']} | {m['pr_auc']} | {m['fpr']:.4f} | "
            f"{cm['tn']} / {cm['fp']} / {cm['fn']} / {cm['tp']} |"
        )

    md.extend([
        "",
        "## 2. ML Detection Model Comparison (Test Split — `sus_or_evil` Ground Truth)",
        "",
        "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for name, m in report["detection_comparison_on_test_sus_or_evil"].items():
        md.append(
            f"| `{name}` | {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | "
            f"{m['f1']:.4f} | {m['roc_auc']} | {m['pr_auc']} | {m['fpr']:.4f} |"
        )

    md.extend([
        "",
        "## 3. SOAR Operational Automation Metrics",
        "",
        "| KPI | Value |",
        "| :--- | :---: |",
        f"| Events Processed | {s['events_processed']} |",
        f"| Total Alerts Raised | {s['total_alerts']} |",
        f"| Alerts Suppressed (Cooldown Dedup) | {s['suppressed_alerts']} |",
        f"| Alert Compression Ratio | **{s['alert_compression_ratio']}x** |",
        f"| Evil Detection Rate | **{s['evil_detection_rate']*100:.2f}%** |",
        f"| Evil Containment Rate (Resolved + HITL + Suppressed) | **{s['evil_containment_rate']*100:.2f}%** |",
        f"| Clean Benign FPR (`sus=0, evil=0`) | **{s['clean_benign_fpr']*100:.2f}%** |",
        f"| Benign FP Containment Rate (vs `evil=0`) | {s['false_positive_containment_rate_vs_evil']*100:.2f}% |",
        f"| Mean Time to Detect (MTTD) | `{s['mttd_ms']:.3f} ms` |",
        f"| Mean Time to Respond (MTTR) | `{s['mttr_ms']:.3f} ms` |",
        f"| Blocked IPs / Tickets Created | {s['blocked_ips_count']} / {s['tickets_count']} |",
        f"| Pending HITL Approvals | {s['pending_approvals_count']} |",
        f"| SHA-256 Audit Chain Integrity | `valid={s['audit_integrity']['valid']}` ({s['audit_integrity']['total_records']} records) |",
        "",
        "## 4. Saved Charts",
        "",
        "![Model Comparison](charts/model_comparison.png)",
        "",
        "![Confusion Matrix](charts/confusion_matrix_hybrid.png)",
        "",
        "![SOAR Operational Summary](charts/soar_operational_summary.png)",
        "",
    ])

    with open(results_dir / "evaluation_summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md))


def evaluate(
    data_dir: Path,
    save_model: bool = True,
    results_dir: Path | None = None,
) -> dict:
    out_dir = results_dir or (REPO_ROOT / "results")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_events, y_train_evil, y_train_sus = _load_csv_as_events(data_dir / "labelled_training_data.csv")
    val_events, y_val_evil, y_val_sus = _load_csv_as_events(data_dir / "labelled_validation_data.csv")
    test_events, y_test_evil, y_test_sus = _load_csv_as_events(data_dir / "labelled_testing_data.csv")

    X_train = extract_matrix(train_events)
    X_val = extract_matrix(val_events)
    X_test = extract_matrix(test_events)

    naive_prob = np.zeros(len(y_test_evil), dtype=np.float32)
    y_train_target = np.maximum(y_train_evil, y_train_sus)
    y_val_target = np.maximum(y_val_evil, y_val_sus)
    y_test_target = np.maximum(y_test_evil, y_test_sus)

    det = LocalHybridDetector(hidden_dim=24, seq_len=10)
    det.fit(X_train, y_train_target, epochs=120, lr=0.03)

    val_comps = det.predict_components(X_val)
    best_thresh = tune_threshold(y_val_target, val_comps["ensemble"])
    t_anom = tune_threshold(y_val_target, val_comps["anomaly"])
    t_mlp = tune_threshold(y_val_target, val_comps["mlp"])
    det.threshold = best_thresh

    test_comps = det.predict_components(X_test)
    model_path = det.save(config.LOCAL_MODEL_PATH) if save_model else None

    comp_evil = {
        "naive_majority_baseline": compute_metrics(y_test_evil, naive_prob, threshold=0.5),
        "benign_anomaly_detector": compute_metrics(y_test_evil, test_comps["anomaly"], threshold=t_anom),
        "weighted_mlp_classifier": compute_metrics(y_test_evil, test_comps["mlp"], threshold=t_mlp),
        "improved_hybrid_ensemble": compute_metrics(y_test_evil, test_comps["ensemble"], threshold=best_thresh),
    }
    comp_sus_evil = {
        "naive_majority_baseline": compute_metrics(y_test_target, naive_prob, threshold=0.5),
        "benign_anomaly_detector": compute_metrics(y_test_target, test_comps["anomaly"], threshold=t_anom),
        "weighted_mlp_classifier": compute_metrics(y_test_target, test_comps["mlp"], threshold=t_mlp),
        "improved_hybrid_ensemble": compute_metrics(y_test_target, test_comps["ensemble"], threshold=best_thresh),
    }

    # End-to-end SOAR automation evaluation on an isolated temp DB
    with tempfile.TemporaryDirectory() as td:
        temp_db = Path(td) / "eval_soar.db"
        temp_model = Path(td) / "det.npz"
        det.save(temp_model)
        pipe = AISOARPipeline(db_path=temp_db, dry_run=True, model_path=temp_model, allow_llm_network=False)

        evil_alerted = benign_alerted = clean_benign_alerted = 0
        evil_contained = benign_contained = 0
        clean_benign_total = int((y_test_target == 0).sum())

        for ev, is_evil, is_any_threat in zip(test_events, y_test_evil, y_test_target):
            res = pipe.process_event(ev, use_llm=False)
            alerted = res["alerted"]
            pb_state = res["alert"]["playbook"]["state"] if alerted else "NONE"
            contained = pb_state in {"RESOLVED", "AWAITING_APPROVAL", "SUPPRESSED"}
            if is_evil:
                evil_alerted += int(alerted)
                evil_contained += int(contained)
            else:
                benign_alerted += int(alerted)
                benign_contained += int(contained)
            if not is_any_threat and alerted:
                clean_benign_alerted += 1

        soar_metrics = pipe.get_metrics()
        total_evil = max(1, int(y_test_evil.sum()))
        total_benign = max(1, int((y_test_evil == 0).sum()))
        soar_metrics.update({
            "evil_detection_rate": round(evil_alerted / total_evil, 4),
            "evil_containment_rate": round(evil_contained / total_evil, 4),
            "benign_alert_fpr_vs_evil": round(benign_alerted / total_benign, 4),
            "false_positive_containment_rate_vs_evil": round(benign_contained / total_benign, 4),
            "clean_benign_fpr": round(clean_benign_alerted / max(1, clean_benign_total), 4),
        })

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_dir": str(data_dir),
        "splits": {
            "train": {"rows": len(train_events), "evil_pos": int(y_train_evil.sum()), "sus_pos": int(y_train_sus.sum())},
            "val": {"rows": len(val_events), "evil_pos": int(y_val_evil.sum()), "sus_pos": int(y_val_sus.sum())},
            "test": {"rows": len(test_events), "evil_pos": int(y_test_evil.sum()), "sus_pos": int(y_test_sus.sum())},
        },
        "saved_model_path": str(model_path) if model_path else None,
        "detection_comparison_on_test_evil": comp_evil,
        "detection_comparison_on_test_sus_or_evil": comp_sus_evil,
        "soar_operational_metrics": soar_metrics,
    }

    report_json = out_dir / "evaluation_report.json"
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    _save_csv_exports(report, out_dir)
    saved_charts = _save_charts(report, out_dir / "charts")
    _save_markdown_summary(report, out_dir)

    print("\n================ AI-SOAR EVALUATION REPORT ================")
    print(f"Dataset: {data_dir}")
    print("\n-- ML Detection Comparison (Test split, 'evil' ground truth) --")
    for name, m in comp_evil.items():
        print(
            f"  {name:28s} | Acc={m['accuracy']:.4f} | Prec={m['precision']:.4f} | "
            f"Rec={m['recall']:.4f} | F1={m['f1']:.4f} | ROC-AUC={m['roc_auc']} | PR-AUC={m['pr_auc']} | FPR={m['fpr']:.4f}"
        )
    print("\n-- ML Detection Comparison (Test split, 'sus_or_evil' ground truth) --")
    for name, m in comp_sus_evil.items():
        print(
            f"  {name:28s} | Acc={m['accuracy']:.4f} | Prec={m['precision']:.4f} | "
            f"Rec={m['recall']:.4f} | F1={m['f1']:.4f} | ROC-AUC={m['roc_auc']} | PR-AUC={m['pr_auc']} | FPR={m['fpr']:.4f}"
        )
    print("\n-- SOAR Operational Automation Metrics --")
    print(f"  Events Processed:         {soar_metrics['events_processed']}")
    print(f"  Alerts Raised:            {soar_metrics['total_alerts']} (Suppressed by Dedup: {soar_metrics['suppressed_alerts']})")
    print(f"  Alert Compression Ratio:  {soar_metrics['alert_compression_ratio']}x")
    print(f"  Evil Detection Rate:      {soar_metrics['evil_detection_rate']*100:.2f}%")
    print(f"  Evil Containment Rate:    {soar_metrics['evil_containment_rate']*100:.2f}%")
    print(f"  Clean Benign FPR:         {soar_metrics['clean_benign_fpr']*100:.2f}%")
    print(f"  MTTD / MTTR (avg):        {soar_metrics['mttd_ms']:.3f} ms / {soar_metrics['mttr_ms']:.3f} ms")
    print(f"  Blocked IPs / Tickets:    {soar_metrics['blocked_ips_count']} / {soar_metrics['tickets_count']}")
    print(f"  Pending HITL Approvals:   {soar_metrics['pending_approvals_count']}")
    print(f"  Audit Chain Valid:        {soar_metrics['audit_integrity']['valid']} ({soar_metrics['audit_integrity']['total_records']} records)")
    print(f"\n[+] Saved JSON, CSV, Markdown reports -> {out_dir}")
    print(f"[+] Saved charts ({len(saved_charts)}) -> {out_dir / 'charts'}")
    return report


def main():
    parser = argparse.ArgumentParser(description="Evaluate AI-SOAR ML detection + SOAR automation metrics.")
    parser.add_argument("--data-dir", default="./Preprocessing/archive_sample")
    parser.add_argument("--no-save-model", action="store_true")
    parser.add_argument("--results-dir", default="./results")
    args = parser.parse_args()
    evaluate(
        data_dir=Path(args.data_dir),
        save_model=not args.no_save_model,
        results_dir=Path(args.results_dir),
    )


if __name__ == "__main__":
    main()
