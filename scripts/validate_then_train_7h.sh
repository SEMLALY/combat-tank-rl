#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p training_v3 training_v3_selfplay

env PYTHONPATH=. .venv/bin/python -u scripts/validate_v3.py \
  2>&1 | tee -a training_v3/validation_100.log
env PYTHONPATH=. .venv/bin/python scripts/validation_gate.py \
  training_v3/validation_100.json --minimum 0.20
scripts/run_v3_selfplay_7h.sh 2>&1 | tee -a training_v3_selfplay/train.log
