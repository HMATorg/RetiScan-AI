#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo "============================================================"
echo "  RetiScan-AI — One-Click macOS / Linux Installer & Launcher"
echo "============================================================"

if [ ! -x ".venv/bin/python" ]; then
  echo "[1/3] Creating isolated Python virtual environment..."
  PYTHON_BIN="$(command -v python3.13 || command -v python3.12 || command -v python3.11 || command -v python3)"
  if [ -z "${PYTHON_BIN:-}" ]; then
    echo "[ERROR] Python 3.11–3.13 is required."
    exit 1
  fi
  "$PYTHON_BIN" -m venv .venv
  echo "[2/3] Installing portable RetiScan-AI dependencies..."
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/pip install -r requirements-portable.txt
fi

echo "[3/3] Running pre-flight verification..."
.venv/bin/python scripts/preflight_check.py

echo "Launching RetiScan-AI on http://localhost:8505 ..."
exec .venv/bin/streamlit run app.py --server.port 8505
