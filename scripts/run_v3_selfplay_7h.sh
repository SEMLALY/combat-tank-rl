#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p training_v3_selfplay

resume_args=()
if [[ -f training_v3_selfplay/agent.pt.latest.pt ]]; then
  resume_args=(--resume-checkpoint training_v3_selfplay/agent.pt.latest.pt)
else
  resume_args=(--resume-checkpoint training_v3/agent.pt.best.pt)
fi

exec env PYTHONPATH=. .venv/bin/python -u -m training.train_v3 \
  --total-steps 50000000 \
  --num-games 8 \
  --rollout-steps 1024 \
  --replay-steps 128 \
  --seed 47 \
  --save-every 50000 \
  --gate-every 250000 \
  --eval-episodes 20 \
  --lr-start 0.000020 \
  --lr-end 0.000003 \
  --ent-start 0.0005 \
  --ent-end 0.0001 \
  --max-hours 7 \
  --selfplay-checkpoints \
    training_v3/agent.pt.step3000000.pt \
    training_v3/agent.pt.step4000000.pt \
    training_v3/agent.pt.step5000000.pt \
  --output training_v3_selfplay/agent.pt \
  "${resume_args[@]}"
