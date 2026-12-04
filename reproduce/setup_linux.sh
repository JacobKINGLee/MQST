#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip check
python fetch_baselines.py
python preflight.py --smoke --report validation/linux_smoke.json
printf '%s\n' 'Environment installed; no formal training started. Configure configs/server.json next.'
