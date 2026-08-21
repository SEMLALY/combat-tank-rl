"""Short, controlled PPO experiment against stationary random opponents.

This is an evidence-gathering path, not the production self-play trainer.
It intentionally favors explicit routing over throughput.

2026-08-17: added during-training episode accounting (completed episodes,
returns, win/loss/draw/scoreless -- distinct from a net-zero "draw" which
still had scoring events, vs. genuinely scoreless), periodic
checkpoint+eval at fixed step milestones (not just a single before/after
comparison), and a FIXED held-out eval seed set reused identically across
every checkpoint and every seed so comparisons are apples-to-apples rather
than re-seeded noise each call.

2026-08-17 (v2): dual-mode held-out eval. Training-episode stochastic stats
are NOT held-out evidence (random opponent + exploration differ every
episode) -- added a stochastic pass over the SAME fixed held-out set used
for the deterministic pass, so "is the policy distribution PPO is actually
optimizing any good on unseen episodes" is measurable, not just "did
argmax consolidate" or "did noisy on-policy training episodes score."
Also added per-interval (not just cumulative) episode outcome breakdown,
and per-checkpoint entropy/action-histogram/top-action-probability measured
against a fixed diagnostic observation batch (reused from
scripts/diagnose_checkpoint.py's methodology) to explain the mechanism
behind any stochastic/deterministic gap.
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
from torch.distributions import Categorical

from config.env_config import RunConfig
from scripts.diagnose_checkpoint import build_fixed_obs_batch
from training.fixed_opponent import FixedRandomOpponentCollector
from training.ppo import (PPOHyperparams, build_model, compute_gae, ppo_update,
                          mask_invalid_logits)

MEANINGS = ["NOOP", "FIRE", "UP", "RIGHT", "LEFT", "DOWN", "UPRIGHT", "UPLEFT",
            "DOWNRIGHT", "DOWNLEFT", "UPFIRE", "RIGHTFIRE", "LEFTFIRE", "DOWNFIRE",
            "UPRIGHTFIRE", "UPLEFTFIRE", "DOWNRIGHTFIRE", "DOWNLEFTFIRE"]

# Fixed, reused identically across every baseline/50K/100K/200K/final eval
# and across all seeds -- offset far from any training seed range so eval
# episodes are never accidentally seen during training.
HELD_OUT_EVAL_SEEDS = list(range(900_000, 900_000 + 20))


def should_finish_rollout(decision_steps: int, num_games: int,
                          real_reward_events: int, min_transitions: int,
                          max_transitions: int, min_real_events: int) -> bool:
    """Stop only at a complete vector step, after enough real signal or cap."""
    transitions = decision_steps * num_games
    if transitions >= max_transitions:
        return True
    return transitions >= min_transitions and real_reward_events >= min_real_events


def explained_variance(prediction: torch.Tensor, target: torch.Tensor) -> float:
    target_var = torch.var(target, unbiased=False)
    if target_var <= 1e-12:
        return float("nan")
    return float((1.0 - torch.var(target - prediction, unbiased=False) / target_var).item())


@torch.no_grad()
def full_batch_policy_kl(model, obs, actions, old_logp) -> float:
    new_logp, _entropy, _value = model.evaluate_actions(obs, actions)
    logratio = new_logp - old_logp
    ratio = logratio.exp()
    return float(((ratio - 1.0) - logratio).mean().item())


def evaluate_fixed(model, cfg, device, seeds=HELD_OUT_EVAL_SEEDS, deterministic=True):
    """One episode per seed, ALL seeds run as one batched collector (one
    game-slot per seed) so the policy forward pass is batched across all of
    them. A game slot is frozen (stops accumulating) the first time it
    reports done, so a slightly-longer episode elsewhere can't contaminate
    an already-finished slot's stats -- exactly one held-out episode per
    seed, still bit-for-bit reproducible (env-wise) since each slot gets
    its own explicit seed. deterministic=False samples from the policy
    (genuinely stochastic -- only the env/opponent is seeded, not the
    policy's own sampling), measuring the actual distribution PPO is
    optimizing on held-out episodes, not noisy on-policy training episodes."""
    n = len(seeds)
    collector = FixedRandomOpponentCollector(cfg, num_games=n, seed=0,
                                              randomize_live_side=True)
    obs = np.stack([collector._reset_game(i, seed=seeds[i]) for i in range(n)])

    totals = [0.0] * n
    scored = [False] * n
    finished = [False] * n
    try:
        while not all(finished):
            obs_t = torch.from_numpy(np.ascontiguousarray(obs)).to(device)
            with torch.no_grad():
                action, _, _ = model.act(obs_t, deterministic=deterministic)
            step = collector.step(action.cpu().numpy())
            for i in range(n):
                if finished[i]:
                    continue
                r = float(step.environment_rewards[i])
                totals[i] += r
                scored[i] = scored[i] or (r != 0.0)
                if bool(step.dones[i]):
                    finished[i] = True
            obs = step.observations
    finally:
        collector.close()

    wins = sum(1 for t in totals if t > 0)
    losses = sum(1 for t in totals if t < 0)
    draws = sum(1 for t, s in zip(totals, scored) if t == 0 and s)
    scoreless = sum(1 for t, s in zip(totals, scored) if t == 0 and not s)
    arr = np.asarray(totals, dtype=np.float32)
    return {
        "episodes": n,
        "mean_return": float(arr.mean()),
        "win_rate": wins / n,
        "loss_rate": losses / n,
        "draw_rate": draws / n,
        "scoreless_rate": scoreless / n,
    }


def dual_mode_eval(model, cfg, device):
    return {
        "deterministic": evaluate_fixed(model, cfg, device, deterministic=True),
        "stochastic": evaluate_fixed(model, cfg, device, deterministic=False),
    }


@torch.no_grad()
def policy_diagnostics(model, diag_batch, device):
    """Entropy / action histogram / top-action-probability on a FIXED
    diagnostic observation batch (same batch every call, same methodology
    as scripts/diagnose_checkpoint.py) -- explains the mechanism behind a
    stochastic/deterministic gap: rising top-action-prob with flat
    deterministic held-out win rate suggests consolidation around a
    non-optimal action; low top-action-prob throughout suggests no
    consolidation has happened yet either way."""
    x = diag_batch.to(device)
    logits, _value = model.forward(x)
    logits = mask_invalid_logits(logits)
    dist = Categorical(logits=logits)
    entropy = dist.entropy()
    top_prob = dist.probs.max(dim=-1).values
    argmax_actions = dist.probs.argmax(dim=-1).cpu().numpy()
    hist = np.bincount(argmax_actions, minlength=18)
    return {
        "entropy_mean": float(entropy.mean().item()),
        "top_action_prob_mean": float(top_prob.mean().item()),
        "action_histogram": {MEANINGS[i]: int(hist[i]) for i in range(18) if hist[i] > 0},
    }


def _bucket(episodes, lo, hi):
    """episodes: list of (completed_at_step, return, scored). Half-open
    interval [lo, hi)."""
    sub = [e for e in episodes if lo <= e[0] < hi]
    n = len(sub)
    if n == 0:
        return {"completed_episodes": 0, "mean_return": 0.0, "win_rate": 0.0,
                "loss_rate": 0.0, "draw_rate": 0.0, "scoreless_rate": 0.0}
    wins = sum(1 for _, r, _ in sub if r > 0)
    losses = sum(1 for _, r, _ in sub if r < 0)
    draws = sum(1 for _, r, s in sub if r == 0 and s)
    scoreless = sum(1 for _, r, s in sub if r == 0 and not s)
    return {
        "completed_episodes": n,
        "mean_return": float(np.mean([r for _, r, _ in sub])),
        "win_rate": wins / n, "loss_rate": losses / n,
        "draw_rate": draws / n, "scoreless_rate": scoreless / n,
    }


def run_experiment(total_steps=20_000, num_games=2, n_steps=64, seed=0,
                    output=None, checkpoint_steps=(50_000, 100_000, 200_000),
                    shaping_scale=0.0, opponent="random",
                    min_rollout_transitions=None, max_rollout_transitions=None,
                    min_real_events=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cfg = RunConfig(num_vec_envs=num_games, num_cpus=1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=PPOHyperparams().lr)
    hp = PPOHyperparams(minibatch_size=min(PPOHyperparams().minibatch_size,
                                            n_steps * num_games))
    fixed_transitions = n_steps * num_games
    min_rollout_transitions = min_rollout_transitions or fixed_transitions
    max_rollout_transitions = max_rollout_transitions or fixed_transitions
    if min_rollout_transitions > max_rollout_transitions:
        raise ValueError("min_rollout_transitions cannot exceed max_rollout_transitions")
    hp.minibatch_size = min(PPOHyperparams().minibatch_size, min_rollout_transitions)
    opponent_fn = ((lambda _i, _side, _obs: 0) if opponent == "noop" else None)
    collector = FixedRandomOpponentCollector(
        cfg, num_games=num_games, seed=seed, randomize_live_side=True,
        opponent_action_fn=opponent_fn).configure_shaping(shaping_scale, PPOHyperparams().gamma)
    obs = collector.reset(seed=seed)

    # fixed diagnostic batch: same seed regardless of experiment seed, so
    # entropy/histogram/top-prob are comparable across all three seeds too.
    diag_batch = build_fixed_obs_batch(cfg, n_frames=200, seed=0)

    t_start = time.time()
    baseline_eval = dual_mode_eval(model, cfg, device)
    baseline_diag = policy_diagnostics(model, diag_batch, device)
    print(json.dumps({"event": "baseline", "seed": seed, "eval": baseline_eval,
                       "diagnostics": baseline_diag}), flush=True)

    # (completed_at_global_step, return, had_any_score) per finished episode
    running_return = [0.0] * num_games
    running_scored = [False] * num_games
    episodes = []
    milestones = sorted(s for s in checkpoint_steps if s <= total_steps)
    next_milestone_idx = 0
    milestone_results = []
    actor_updates = 0
    value_only_updates = 0

    global_step = 0
    try:
        while global_step < total_steps:
            obs_buf, act_buf, logp_buf = [], [], []
            rew_buf, done_buf, val_buf = [], [], []
            env_rew_buf, shaping_rew_buf = [], []
            rollout_real_events = 0
            decision_steps = 0
            while True:
                obs_t = torch.from_numpy(np.ascontiguousarray(obs)).to(device)
                action, logp, value = model.act(obs_t)
                result = collector.step(action.cpu().numpy())
                obs_buf.append(obs_t)
                act_buf.append(action)
                logp_buf.append(logp)
                rew_buf.append(torch.from_numpy(result.rewards).to(device))
                env_rew_buf.append(torch.from_numpy(result.environment_rewards).to(device))
                shaping_rew_buf.append(torch.from_numpy(result.shaping_rewards).to(device))
                done_buf.append(torch.from_numpy(result.dones).to(device))
                val_buf.append(value)
                obs = result.observations
                global_step += num_games
                decision_steps += 1
                rollout_real_events += int(np.count_nonzero(result.environment_rewards))

                for i in range(num_games):
                    r = float(result.environment_rewards[i])
                    running_return[i] += r
                    running_scored[i] = running_scored[i] or (r != 0.0)
                    if bool(result.dones[i]):
                        episodes.append((global_step, running_return[i], running_scored[i]))
                        running_return[i] = 0.0
                        running_scored[i] = False

                while (next_milestone_idx < len(milestones)
                       and global_step >= milestones[next_milestone_idx]):
                    m = milestones[next_milestone_idx]
                    ev = dual_mode_eval(model, cfg, device)
                    diag = policy_diagnostics(model, diag_batch, device)
                    lo = milestones[next_milestone_idx - 1] if next_milestone_idx > 0 else 0
                    interval_stats = _bucket(episodes, lo, m)
                    cumulative_stats = _bucket(episodes, 0, m)
                    record = {"event": "milestone", "seed": seed, "step": m,
                              "elapsed_s": time.time() - t_start,
                              "held_out_eval": ev, "diagnostics": diag,
                              "interval_stats": interval_stats,
                              "cumulative_train_stats": cumulative_stats}
                    milestone_results.append(record)
                    print(json.dumps(record), flush=True)
                    if output:
                        ckpt_path = f"{output}.step{m}.pt"
                        os.makedirs(os.path.dirname(ckpt_path) or ".", exist_ok=True)
                        torch.save({"policy_state_dict": model.state_dict(),
                                    "step": m, "seed": seed}, ckpt_path)
                    next_milestone_idx += 1

                if global_step >= total_steps or should_finish_rollout(
                        decision_steps, num_games, rollout_real_events,
                        min_rollout_transitions, max_rollout_transitions,
                        min_real_events):
                    break

            with torch.no_grad():
                _, _, last_value = model.act(
                    torch.from_numpy(np.ascontiguousarray(obs)).to(device))
            rewards = torch.stack(rew_buf)
            dones = torch.stack(done_buf)
            values = torch.stack(val_buf)
            advantages, returns = compute_gae(rewards, values, dones, last_value,
                                               hp.gamma, hp.gae_lambda)
            env_rewards = torch.stack(env_rew_buf)
            shaping_rewards = torch.stack(shaping_rew_buf)
            value_explained_variance = explained_variance(values.reshape(-1), returns.reshape(-1))
            has_training_signal = bool((env_rewards != 0).any().item() or
                                       (shaping_rewards != 0).any().item())
            metrics = ppo_update(
                model, optimizer, torch.cat(obs_buf), torch.cat(act_buf),
                torch.cat(logp_buf), advantages.reshape(-1), returns.reshape(-1),
                values.reshape(-1), hp, update_policy=has_training_signal,
                update_trunk=has_training_signal,
            )
            actor_updates += int(has_training_signal)
            value_only_updates += int(not has_training_signal)
            post_update_kl = full_batch_policy_kl(
                model, torch.cat(obs_buf), torch.cat(act_buf), torch.cat(logp_buf))
            print(json.dumps({"event": "update", "step": global_step,
                               "ppo_batch": decision_steps * num_games,
                               "decision_steps": decision_steps,
                               "real_reward_events": int((env_rewards != 0).sum().item()),
                               "positive_reward_events": int((env_rewards > 0).sum().item()),
                               "negative_reward_events": int((env_rewards < 0).sum().item()),
                               "shaping_events": int((shaping_rewards != 0).sum().item()),
                               "advantage_mean": float(advantages.mean().item()),
                               "advantage_std": float(advantages.std().item()),
                               "return_mean": float(returns.mean().item()),
                               "explained_variance": value_explained_variance,
                               "update_kind": "actor_critic" if has_training_signal else "value_head_only",
                               "actor_updates": actor_updates,
                               "value_only_updates": value_only_updates,
                               "entropy": metrics["entropy"],
                               "approx_kl": metrics["approx_kl"],
                               "post_update_full_batch_kl": post_update_kl,
                               "early_stopped_kl": metrics["early_stopped_kl"],
                               "advantage_guard_triggered": metrics["advantage_guard_triggered"],
                               "trunk_grad_norm": metrics["trunk_grad_norm"],
                               "policy_grad_norm": metrics["policy_grad_norm"],
                               "value_grad_norm": metrics["value_grad_norm"]}), flush=True)
    finally:
        collector.close()

    final_eval = dual_mode_eval(model, cfg, device)
    final_diag = policy_diagnostics(model, diag_batch, device)
    report = {
        "seed": seed, "steps": global_step, "wall_clock_s": time.time() - t_start,
        "shaping_scale": shaping_scale, "opponent": opponent,
        "min_rollout_transitions": min_rollout_transitions,
        "max_rollout_transitions": max_rollout_transitions,
        "min_real_events": min_real_events,
        "actor_updates": actor_updates, "value_only_updates": value_only_updates,
        "baseline_eval": baseline_eval, "baseline_diagnostics": baseline_diag,
        "final_eval": final_eval, "final_diagnostics": final_diag,
        "milestones": milestone_results,
    }
    if output:
        os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
        torch.save({"policy_state_dict": model.state_dict(), "report": report}, output)
        with open(f"{output}.report.json", "w") as f:
            json.dump(report, f, indent=2)
    print(json.dumps({"event": "final_report", **report}, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-steps", type=int, default=20_000)
    parser.add_argument("--num-games", type=int, default=2)
    parser.add_argument("--n-steps", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default=None)
    parser.add_argument("--checkpoint-steps", type=int, nargs="*",
                         default=[50_000, 100_000, 200_000])
    parser.add_argument("--shaping-scale", type=float, default=0.0)
    parser.add_argument("--opponent", choices=["random", "noop"], default="random")
    parser.add_argument("--min-rollout-transitions", type=int, default=None)
    parser.add_argument("--max-rollout-transitions", type=int, default=None)
    parser.add_argument("--min-real-events", type=int, default=0)
    args = parser.parse_args()
    run_experiment(total_steps=args.total_steps, num_games=args.num_games,
                    n_steps=args.n_steps, seed=args.seed, output=args.output,
                    checkpoint_steps=tuple(args.checkpoint_steps),
                    shaping_scale=args.shaping_scale, opponent=args.opponent,
                    min_rollout_transitions=args.min_rollout_transitions,
                    max_rollout_transitions=args.max_rollout_transitions,
                    min_real_events=args.min_real_events)


if __name__ == "__main__":
    main()
