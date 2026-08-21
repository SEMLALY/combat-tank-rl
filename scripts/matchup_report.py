"""
Diagnostic (not part of the training pipeline): runs the current checkpoint
against all four eval/benchmarks.py bots and reports win rate, scoreless
rate, and movement amount per matchup separately -- distinguishes "doesn't
initiate engagement" from a general skill gap (see training/train.py
docstring context / this run's diagnosis request).

Movement amount: fraction of the agent's own decision steps where its
chosen action was NOT in {NOOP, UP, DOWN} (all three confirmed functionally
inert in this env via scripts/verify_action_space.py), i.e. actually
issued a LEFT/RIGHT/diagonal/…FIRE combo that has real effect.
"""
import argparse
import json
import time

import numpy as np
import torch

from config.env_config import RunConfig
from envs.factory import make_raw_env
from envs.preprocessing import FrameStacker, append_agent_indicator
from eval.benchmarks import BENCHMARKS, get_ram
from training.ppo import build_model

INERT_ACTIONS = {0, 2, 5}  # NOOP, UP, DOWN -- confirmed no-ops this variant


def play(model, opponent, cfg, device, spawn_side, deterministic=True):
    env = make_raw_env(cfg.env_kwargs)
    env.reset()
    opponent.reset()
    stacker = FrameStacker(num_stack=4, size=cfg.obs_shape[1:])
    other = "second_0" if spawn_side == "first_0" else "first_0"
    agent_idx = 0 if spawn_side == "first_0" else 1
    use_indicator = cfg.wrapper_spec.get("agent_indicator", False)
    first = True
    rewards = {spawn_side: 0.0, other: 0.0}
    n_agent_steps = 0
    n_moved = 0
    for agent in env.agent_iter():
        obs, reward, term, trunc, info = env.last()
        rewards[agent] += reward
        if term or trunc:
            action = None
        elif agent == spawn_side:
            stacked = stacker.reset(obs) if first else stacker.push(obs)
            first = False
            if use_indicator:
                stacked = append_agent_indicator(stacked, agent_idx)
            obs_t = torch.from_numpy(np.ascontiguousarray(stacked)).unsqueeze(0).to(device)
            with torch.no_grad():
                action, _lp, _v = model.act(obs_t, deterministic=deterministic)
            action = int(action.item())
            n_agent_steps += 1
            if action not in INERT_ACTIONS:
                n_moved += 1
        else:
            ram = get_ram(env)
            action = opponent.act(observation=obs, ram=ram)
        env.step(action)
    env.close()
    return rewards[spawn_side], rewards[other], n_agent_steps, n_moved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/latest.pt")
    ap.add_argument("--n-episodes", type=int, default=6)
    ap.add_argument("--append-log", default=None,
                     help="path to a .jsonl file to append the full result to")
    ap.add_argument("--device", default=None,
                     help="force a device (e.g. 'cpu') to avoid GPU contention "
                          "with a concurrently-running training process")
    args = ap.parse_args()

    cfg = RunConfig()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_model(cfg).to(device)
    payload = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(payload.get("policy_state_dict", payload))
    model.eval()
    ckpt_step = payload.get("step", None)

    n_episodes = args.n_episodes
    print(f"{'opponent':12s} {'win%':>6s} {'loss%':>6s} {'draw%':>6s} {'scoreless%':>10s} "
          f"{'mean_diff':>10s} {'move_frac':>10s}")
    results = {}
    for opp_name in BENCHMARKS:
        wins = losses = draws = scoreless = 0
        diffs = []
        move_fracs = []
        for i in range(n_episodes):
            opp = BENCHMARKS[opp_name](seed=i)
            spawn = "first_0" if i % 2 == 0 else "second_0"
            r_self, r_opp, n_steps, n_moved = play(model, opp, cfg, device, spawn)
            diff = r_self - r_opp
            diffs.append(diff)
            move_fracs.append(n_moved / max(n_steps, 1))
            if r_self == 0 and r_opp == 0:
                scoreless += 1
            if diff > 0:
                wins += 1
            elif diff < 0:
                losses += 1
            else:
                draws += 1
        results[opp_name] = dict(wins=wins, losses=losses, draws=draws, scoreless=scoreless,
                                  mean_diff=np.mean(diffs), move_frac=np.mean(move_fracs))
        r = results[opp_name]
        print(f"{opp_name:12s} {100*r['wins']/n_episodes:6.1f} {100*r['losses']/n_episodes:6.1f} "
              f"{100*r['draws']/n_episodes:6.1f} {100*r['scoreless']/n_episodes:10.1f} "
              f"{r['mean_diff']:10.2f} {r['move_frac']:10.3f}")

    print("\n--- random-policy movement baseline (for comparison) ---")
    from eval.benchmarks import RandomBenchmark
    rb = RandomBenchmark(seed=0)
    moved = sum(1 for _ in range(2000) if rb.act() not in INERT_ACTIONS)
    random_move_frac = moved / 2000
    print(f"random policy move_frac: {random_move_frac:.3f} (expected ~{1 - len(INERT_ACTIONS)/18:.3f} for uniform-random over 18 actions)")

    if args.append_log:
        record = {
            "timestamp_unix": time.time(),
            "checkpoint": args.ckpt,
            "step": ckpt_step,
            "n_episodes": n_episodes,
            "results": {
                name: {k: (float(v) if not isinstance(v, int) else v) for k, v in r.items()}
                for name, r in results.items()
            },
            "random_move_frac_baseline": random_move_frac,
        }
        with open(args.append_log, "a") as f:
            f.write(json.dumps(record) + "\n")
        print(f"\nappended to {args.append_log}")


if __name__ == "__main__":
    main()
