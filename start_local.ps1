# One-command local AI-SOAR launcher for Windows PowerShell (no Docker/GPU required)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "=== AI-SOAR Local Startup ===" -ForegroundColor Cyan

if (-not (Test-Path ".\Preprocessing\archive_sample\labelled_training_data.csv")) {
    Write-Host "[1/3] Generating sample BETH-schema dataset..."
    python scripts/generate_sample_beth.py
} else {
    Write-Host "[1/3] Sample dataset already present."
}

if (-not (Test-Path ".\results\evaluation_report.json") -or -not (Test-Path ".\soar\runtime\local_hybrid_detector.npz")) {
    Write-Host "[2/3] Training local hybrid detector & generating benchmark reports/charts..."
    python soar/evaluate_soar.py --data-dir ./Preprocessing/archive_sample
} else {
    Write-Host "[2/3] Saved detector and benchmark reports found."
}

Write-Host "[3/3] Starting AI-SOAR SOC Command Center at http://127.0.0.1:5000 ..." -ForegroundColor Green
python -m soar.app
