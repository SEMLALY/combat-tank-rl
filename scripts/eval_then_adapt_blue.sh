#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
scripts/eval_blue_baselines.sh
scripts/run_blue_adaptation.sh 2>&1 | tee -a training_blue/train.log
