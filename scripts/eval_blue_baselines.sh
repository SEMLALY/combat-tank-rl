#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p training_blue
env PYTHONPATH=. .venv/bin/python -u scripts/validate_v3.py \
  --checkpoint training_v3/agent.pt.best.pt \
  --episodes 20 --deterministic-episodes 20 \
  --output training_blue/baseline_5m.json \
  2>&1 | tee -a training_blue/baseline_5m.log
env PYTHONPATH=. .venv/bin/python -u scripts/validate_v3.py \
  --checkpoint training_v3_selfplay/agent.pt.best.pt \
  --episodes 20 --deterministic-episodes 20 \
  --output training_blue/baseline_7m.json \
  2>&1 | tee -a training_blue/baseline_7m.log
