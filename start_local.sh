#!/usr/bin/env bash
# One-command local AI-SOAR launcher for Linux/macOS/WSL (no Docker/GPU required)
set -euo pipefail
cd "$(dirname "$0")"

echo "=== AI-SOAR Local Startup ==="
if [ ! -f "./Preprocessing/archive_sample/labelled_training_data.csv" ]; then
  echo "[1/3] Generating sample BETH-schema dataset..."
  python3 scripts/generate_sample_beth.py
fi

if [ ! -f "./results/evaluation_report.json" ] || [ ! -f "./soar/runtime/local_hybrid_detector.npz" ]; then
  echo "[2/3] Training local hybrid detector & generating benchmark reports/charts..."
  python3 soar/evaluate_soar.py --data-dir ./Preprocessing/archive_sample
fi

echo "[3/3] Starting AI-SOAR SOC Command Center at http://127.0.0.1:5000 ..."
python3 -m soar.app
