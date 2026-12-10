#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
bash scripts/install_attention.sh
.venv/bin/python -m ipykernel install --sys-prefix --name poetry-grpo --display-name "Python (poetry-grpo)"
