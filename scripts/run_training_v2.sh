#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p training_v2

resume_args=()
if [[ -f training_v2/agent.pt.latest.pt ]]; then
  resume_args=(--resume-checkpoint training_v2/agent.pt.latest.pt)
else
  resume_args=(--init-checkpoint overnight_5m/agent.pt.step250000.pt)
fi

exec env PYTHONPATH=. .venv/bin/python -u -m training.train_recurrent_random \
  --total-steps 2000000 \
  --num-games 8 \
  --rollout-steps 256 \
  --seed 11 \
  --opponent random \
  --parallel-envs \
  --save-every 50000 \
  --eval-episodes 30 \
  --target-kl 0.005 \
  --ent-coef-start 0.005 \
  --ent-coef-end 0.001 \
  --lr-start 0.00005 \
  --lr-end 0.00001 \
  --checkpoint-steps 250000 500000 1000000 1500000 2000000 \
  --output training_v2/agent.pt \
  "${resume_args[@]}"
