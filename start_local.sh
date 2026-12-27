#!/usr/bin/env bash
# One-command local AI-SOAR launcher for Linux/macOS/WSL (no Docker/GPU required)
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="python3"
if [ -x "./.venv/bin/python" ]; then
  PYTHON="./.venv/bin/python"
fi

echo "=== AI-SOAR Local Startup ==="
if [ ! -f "./Preprocessing/archive_sample/labelled_training_data.csv" ]; then
  echo "[1/3] Generating sample BETH-schema dataset..."
  "$PYTHON" scripts/generate_sample_beth.py
fi

if [ ! -f "./results/evaluation_report.json" ] || [ ! -f "./soar/runtime/local_hybrid_detector.npz" ]; then
  echo "[2/3] Training local hybrid detector & generating benchmark reports/charts..."
  "$PYTHON" soar/evaluate_soar.py --data-dir ./Preprocessing/archive_sample
fi

echo "[3/3] Starting AI-SOAR SOC Command Center at http://127.0.0.1:5000 ..."
"$PYTHON" -m soar.app
