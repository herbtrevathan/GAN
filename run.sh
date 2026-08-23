#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -d .venv ]; then python3 -m venv .venv; fi
source .venv/bin/activate
python -m pip install -q --upgrade pip
python -m pip install -q -r requirements.txt
python experiment.py | tee results/latest-console.txt
python scripts/build_report.py
python tests/validate.py
echo "Complete. Open results/customer-report.html"
