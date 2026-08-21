#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p training_mixed

resume_args=()
if [[ -f training_mixed/agent.pt.latest.pt ]]; then
  resume_args=(--resume-checkpoint training_mixed/agent.pt.latest.pt)
else
  resume_args=(--init-checkpoint training_v2/agent.pt.best.pt)
fi

exec env PYTHONPATH=. .venv/bin/python -u -m training.train_recurrent_random \
  --total-steps 5000000 \
  --num-games 8 \
  --rollout-steps 256 \
  --seed 23 \
  --opponent mixed \
  --parallel-envs \
  --save-every 50000 \
  --eval-episodes 20 \
  --target-kl 0.003 \
  --ent-coef-start 0.003 \
  --ent-coef-end 0.001 \
  --lr-start 0.00002 \
  --lr-end 0.000005 \
  --checkpoint-steps 500000 1000000 2000000 3000000 4000000 5000000 \
  --output training_mixed/agent.pt \
  "${resume_args[@]}"
