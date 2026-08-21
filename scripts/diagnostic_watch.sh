#!/usr/bin/env bash
# Runs alongside a live training process (does NOT touch it). Polls
# checkpoints/status.json and, at each step milestone since the resume
# point, runs scripts/diagnose_checkpoint.py against the current checkpoint
# and appends the result to checkpoints/diagnostic_log.jsonl -- forced to
# --device cpu so it never contends with training's GPU usage.
#
# Milestones: three tiers, each defined as (steps-since-resume threshold,
# interval to use before that threshold). v3 restart (2026-08-17) uses an
# ultra-tight first tier (300K steps, up to +3M) specifically to catch a
# repeat of either failure story (dead conv1, or the oscillating-instability
# pattern from the bias-reset attempt) within the first few million steps
# rather than 10-15M steps in, as happened twice before. Falls back to 1.5M
# (up to +10M), then 5M indefinitely.
#
# When two consecutive diagnostic entries both show
# unique_argmax_actions >= DIFFERENTIATION_THRESHOLD, this is logged as
# "genuine differentiation" (distinct from a single frozen action just
# happening to change) and scripts/matchup_report.py is run once and
# appended to checkpoints/matchup_log.jsonl -- also forced to CPU.
set -u
cd "$(dirname "$0")/.."

STATUS=checkpoints/status.json
DIAG_LOG=checkpoints/diagnostic_log.jsonl
MATCHUP_LOG=checkpoints/matchup_log.jsonl
WATCH_LOG=checkpoints/diagnostic_watch.log
POLL_SECS=60
# (threshold_steps_since_resume, interval) -- first row whose threshold is
# not yet reached determines the current interval.
TIER_THRESHOLDS=(3000000 10000000)
TIER_INTERVALS=(300000 1500000)
FINAL_INTERVAL=5000000
DIFFERENTIATION_THRESHOLD=4
CONV1_ALARM_STEPS=3000000
CONV1_ALARM_FRAC=0.95

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$WATCH_LOG"; }

wait_for_status() {
    while [ ! -f "$STATUS" ]; do sleep 5; done
}

current_interval() {
    local since_resume=$1
    local i
    for i in "${!TIER_THRESHOLDS[@]}"; do
        if [ "$since_resume" -lt "${TIER_THRESHOLDS[$i]}" ]; then
            echo "${TIER_INTERVALS[$i]}"
            return
        fi
    done
    echo "$FINAL_INTERVAL"
}

wait_for_status
resume_step=$(python3 -c "import json; print(json.load(open('$STATUS'))['last_step'])")
log "watcher started (v3 restart), resume_step=$resume_step, tiers: 300K up to +3M, 1.5M up to +10M, 5M thereafter"

next_milestone=$resume_step
prev_unique_actions=""
differentiation_flagged=0

while true; do
    if [ -f "$STATUS" ]; then
        cur_step=$(python3 -c "import json; print(json.load(open('$STATUS'))['last_step'])" 2>/dev/null || echo 0)
        if [ -n "$cur_step" ] && [ "$cur_step" -ge "$next_milestone" ] 2>/dev/null; then
            log "step $cur_step crossed milestone $next_milestone -- running diagnose_checkpoint.py"
            source .venv/bin/activate
            PYTHONPATH=. python scripts/diagnose_checkpoint.py \
                --ckpt checkpoints/latest.pt --append-log "$DIAG_LOG" --device cpu >/dev/null 2>>"$WATCH_LOG"

            # read back the JSON line we just appended -- more robust than
            # parsing captured stdout/stderr, which can be corrupted by
            # unrelated library warning noise
            read_field() {
                tail -1 "$DIAG_LOG" | python3 -c "
import sys, json
d = json.loads(sys.stdin.read())
keys = '$1'.split('.')
v = d
for k in keys:
    v = v[k]
print(v)
" 2>/dev/null
            }
            unique_actions=$(read_field unique_argmax_actions)
            conv1_dead=$(read_field relu_would_be_dead_frac.conv1)
            logit_absmax=$(read_field policy_logits.absmax)
            entropy=$(read_field entropy_mean)
            log "diagnostic: step_since_resume=$((cur_step - resume_step)) unique_argmax_actions=$unique_actions conv1_would_be_dead=$conv1_dead logit_absmax=$logit_absmax entropy=$entropy"

            # explicit alarm: conv1 still saturated by the requested checkpoint
            since_resume=$((cur_step - resume_step))
            if [ "$since_resume" -ge "$CONV1_ALARM_STEPS" ] && [ -n "$conv1_dead" ]; then
                over_threshold=$(python3 -c "print(1 if $conv1_dead >= $CONV1_ALARM_FRAC else 0)" 2>/dev/null)
                if [ "$over_threshold" = "1" ]; then
                    log "*** ALARM: conv1_would_be_dead=$conv1_dead is still >= $CONV1_ALARM_FRAC at +$since_resume steps since resume (threshold was +$CONV1_ALARM_STEPS) -- same non-recovery pattern as before. Report this, do not assume it will self-correct. ***"
                fi
            fi

            if [ -n "$unique_actions" ] && [ "$unique_actions" -ge "$DIFFERENTIATION_THRESHOLD" ] 2>/dev/null; then
                if [ -n "$prev_unique_actions" ] && [ "$prev_unique_actions" -ge "$DIFFERENTIATION_THRESHOLD" ] 2>/dev/null; then
                    if [ "$differentiation_flagged" -eq 0 ]; then
                        log "*** GENUINE DIFFERENTIATION REACHED *** two consecutive checks with unique_argmax_actions >= $DIFFERENTIATION_THRESHOLD (prev=$prev_unique_actions, now=$unique_actions). Running full matchup_report.py..."
                        PYTHONPATH=. python scripts/matchup_report.py \
                            --ckpt checkpoints/latest.pt --append-log "$MATCHUP_LOG" --device cpu 2>&1 | tee -a "$WATCH_LOG"
                        log "*** matchup table appended to $MATCHUP_LOG -- this one IS meaningful, policy shows real differentiation, not a frozen action ***"
                        differentiation_flagged=1
                    fi
                fi
            fi
            prev_unique_actions="$unique_actions"

            interval=$(current_interval "$since_resume")
            next_milestone=$((next_milestone + interval))
        fi
    fi
    sleep "$POLL_SECS"
done
