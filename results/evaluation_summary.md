# AI-SOAR Evaluation Summary & Benchmark Results

- **Generated (UTC):** `2026-12-27T13:09:24.322515+00:00`
- **Dataset Directory:** `Preprocessing\archive_sample`
- **Splits:** Train `1500` rows (`evil=19`, `sus=51`), Val `500` rows (`evil=53`, `sus=70`), Test `600` rows (`evil=527`, `sus=537`)

> **Note:** When run against `Preprocessing/archive_sample/`, these metrics validate the complete
> end-to-end local AI-SOAR system under BETH's extreme class-shift (mostly benign train → attack-heavy test).
> Re-run `python soar/evaluate_soar.py --data-dir ./Preprocessing/archive` after downloading the full Kaggle BETH dataset
> to replace these numbers with real-world dataset scores.

## 1. ML Detection Model Comparison (Test Split — `evil` Ground Truth)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | TN / FP / FN / TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `naive_majority_baseline` | 0.1217 | 0.0000 | 0.0000 | 0.0000 | 0.5 | 0.8787 | 0.0000 | 73 / 0 / 527 / 0 |
| `benign_anomaly_detector` | 0.9833 | 0.9814 | 1.0000 | 0.9906 | 0.9384 | 0.9816 | 0.1370 | 63 / 10 / 0 / 527 |
| `weighted_mlp_classifier` | 0.9833 | 0.9814 | 1.0000 | 0.9906 | 1.0 | 1.0 | 0.1370 | 63 / 10 / 0 / 527 |
| `improved_hybrid_ensemble` | 0.9833 | 0.9814 | 1.0000 | 0.9906 | 1.0 | 1.0 | 0.1370 | 63 / 10 / 0 / 527 |

## 2. ML Detection Model Comparison (Test Split — `sus_or_evil` Ground Truth)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `naive_majority_baseline` | 0.1050 | 0.0000 | 0.0000 | 0.0000 | 0.5 | 0.8954 | 0.0000 |
| `benign_anomaly_detector` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0 | 1.0 | 0.0000 |
| `weighted_mlp_classifier` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0 | 1.0 | 0.0000 |
| `improved_hybrid_ensemble` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0 | 1.0 | 0.0000 |

## 3. SOAR Operational Automation Metrics

| KPI | Value |
| :--- | :---: |
| Events Processed | 600 |
| Total Alerts Raised | 549 |
| Alerts Suppressed (Cooldown Dedup) | 447 |
| Alert Compression Ratio | **5.88x** |
| Evil Detection Rate | **100.00%** |
| Evil Containment Rate (Resolved + HITL + Suppressed) | **85.01%** |
| Clean Benign FPR (`sus=0, evil=0`) | **19.05%** |
| Benign FP Containment Rate (vs `evil=0`) | 12.33% |
| Mean Time to Detect (MTTD) | `7.805 ms` |
| Mean Time to Respond (MTTR) | `7.484 ms` |
| Blocked IPs / Tickets Created | 2 / 10 |
| Pending HITL Approvals | 6 |
| SHA-256 Audit Chain Integrity | `valid=True` (1042 records) |

## 4. Saved Charts

![Model Comparison](charts/model_comparison.png)

![Confusion Matrix](charts/confusion_matrix_hybrid.png)

![SOAR Operational Summary](charts/soar_operational_summary.png)
