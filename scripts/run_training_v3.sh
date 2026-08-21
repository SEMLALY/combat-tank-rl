#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p training_v3

resume_args=()
if [[ -f training_v3/agent.pt.latest.pt ]]; then
  resume_args=(--resume-checkpoint training_v3/agent.pt.latest.pt)
else
  resume_args=(--init-checkpoint training_mixed/agent.pt.best.pt)
fi

exec env PYTHONPATH=. .venv/bin/python -u -m training.train_v3 \
  --total-steps 5000000 \
  --num-games 8 \
  --rollout-steps 1024 \
  --replay-steps 128 \
  --seed 31 \
  --save-every 50000 \
  --gate-every 250000 \
  --eval-episodes 20 \
  --output training_v3/agent.pt \
  "${resume_args[@]}"
