#!/usr/bin/env bash
# One-shot watcher: polls checkpoints/status.json and, once training crosses
# TARGET_STEP, renders a clip from the checkpoint that crossed it, then exits.
# Runs detached (nohup) so it survives independently of any chat session --
# this is expected to take hours.
set -u
cd "$(dirname "$0")/.."

TARGET_STEP="${1:-40000000}"
OUT="${2:-eval/session_40M.mp4}"
STATUS=checkpoints/status.json
POLL_SECS=60

echo "[watch] waiting for last_step >= $TARGET_STEP (polling every ${POLL_SECS}s)"

while true; do
    if [ -f "$STATUS" ]; then
        step=$(python3 -c "import json; print(json.load(open('$STATUS'))['last_step'])" 2>/dev/null || echo 0)
        if [ -n "$step" ] && [ "$step" -ge "$TARGET_STEP" ] 2>/dev/null; then
            ckpt=$(python3 -c "import json; print(json.load(open('$STATUS'))['last_checkpoint'])")
            echo "[watch] reached step $step (ckpt=$ckpt) -- rendering to $OUT"
            source .venv/bin/activate
            PYTHONPATH=. python scripts/render_video.py \
                --ckpt "$ckpt" --out "$OUT" \
                --allow-unconfirmed-wrapper --fps 60 --max-frames 1800
            echo "[watch] done: $OUT"
            break
        fi
    fi
    sleep "$POLL_SECS"
done
