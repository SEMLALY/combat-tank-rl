#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p training_shaped_league/selection

run_candidate() {
  local name="$1"
  local checkpoint="$2"
  local output="training_shaped_league/selection/${name}.json"
  local log="training_shaped_league/selection/${name}.log"
  if [[ -f "$output" ]]; then
    echo "[selection] ${name}: complete, skipping"
    return
  fi
  echo "[selection] ${name}: evaluating ${checkpoint}"
  PYTHONPATH=. .venv/bin/python -u scripts/validate_v3.py \
    --checkpoint "$checkpoint" \
    --episodes 100 \
    --deterministic-episodes 20 \
    --batch-size 20 \
    --seed-start 2100000 \
    --output "$output" 2>&1 | tee -a "$log"
}

run_candidate shaped_11m training_shaped_league/agent.pt.step11000000.pt
run_candidate shaped_14m training_shaped_league/agent.pt.step14000000.pt
run_candidate shaped_latest_14_2m training_shaped_league/agent.pt.latest.pt

echo "[selection] all shaped candidate evaluations complete"
