#!/usr/bin/env bash
set -euo pipefail

task_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export TRACKIO_DIR="${TRACKIO_DIR:-$task_dir/artifacts/trackio}"
export GRADIO_SHARE=false
exec "$task_dir/.venv/bin/python" -m trackio.cli show "$@" --project poetry-grpo --host 127.0.0.1
