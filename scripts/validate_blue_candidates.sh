#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p training_blue/selection

run_candidate() {
  local name="$1"
  local checkpoint="$2"
  local output="training_blue/selection/${name}.json"
  local log="training_blue/selection/${name}.log"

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

run_candidate original_5m training_v3/agent.pt.best.pt
run_candidate original_7m training_v3_selfplay/agent.pt.best.pt
run_candidate blue_best_6m training_blue/agent.pt.best.pt
run_candidate blue_final_7m training_blue/agent.pt.latest.pt

echo "[selection] all candidate evaluations complete"
