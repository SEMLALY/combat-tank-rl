#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p training_shaped_league

resume_args=()
reset_args=()
if [[ -f training_shaped_league/agent.pt.latest.pt ]]; then
  resume_args=(--resume-checkpoint training_shaped_league/agent.pt.latest.pt)
else
  # The robust official-pipeline winner. Never initialize from an unvalidated
  # intermediate checkpoint produced by the superseded unshaped run.
  resume_args=(--resume-checkpoint training_blue/agent.pt.latest.pt)
  reset_args=(--reset-best-score)
fi

exec env PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -u -m training.train_v3 \
  --total-steps 15000000 \
  --num-games 8 \
  --rollout-steps 1024 \
  --replay-steps 128 \
  --seed 73 \
  --save-every 100000 \
  --gate-every 500000 \
  --eval-episodes 10 \
  --lr-start 0.000005 \
  --lr-end 0.000001 \
  --ent-start 0.0004 \
  --ent-end 0.0001 \
  --dense-shaping \
  --selfplay-checkpoints \
    training_blue/agent.pt.latest.pt \
    training_blue/agent.pt.best.pt \
    training_v3/agent.pt.best.pt \
    training_v3_selfplay/agent.pt.best.pt \
  --output training_shaped_league/agent.pt \
  "${resume_args[@]}" "${reset_args[@]}"
