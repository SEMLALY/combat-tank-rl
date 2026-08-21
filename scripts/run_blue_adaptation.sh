#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p training_blue
resume_args=()
reset_args=()
if [[ -f training_blue/agent.pt.latest.pt ]]; then
  resume_args=(--resume-checkpoint training_blue/agent.pt.latest.pt)
else
  resume_args=(--resume-checkpoint training_v3/agent.pt.best.pt)
  reset_args=(--reset-best-score)
fi
exec env PYTHONPATH=. .venv/bin/python -u -m training.train_v3 \
  --total-steps 7000000 \
  --num-games 8 \
  --rollout-steps 1024 \
  --replay-steps 128 \
  --seed 59 \
  --save-every 50000 \
  --gate-every 250000 \
  --eval-episodes 20 \
  --lr-start 0.000010 \
  --lr-end 0.000003 \
  --ent-start 0.0010 \
  --ent-end 0.0003 \
  --output training_blue/agent.pt \
  "${resume_args[@]}" "${reset_args[@]}"
