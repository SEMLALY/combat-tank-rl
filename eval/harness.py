"""
Checkpoint comparison harness.

Pipeline: fast triage (~4 eps) across all checkpoints vs both benchmarks ->
thorough eval (~15 eps) on top candidates -> direct head-to-head between
leaders (both spawn sides). Reports per checkpoint: mean reward differential,
scoreless-rate, direct-vs-ricochet hit split (best-effort, derived from the
info dict if the env surfaces it -- combat_tank_v2's info dict is currently
empty in stock PettingZoo, so this falls back to "unavailable" rather than
guessing), and left/right spawn split.
"""
import argparse
import glob
import os
from dataclasses import dataclass, field

import numpy as np
import torch

from config.env_config import RunConfig, assert_wrapper_spec_confirmed
from envs.factory import make_raw_env
from envs.preprocessing import FrameStacker, append_agent_indicator
from eval.benchmarks import BENCHMARKS, get_ram
from training.ppo import build_model


@dataclass
class EpisodeResult:
    agent_reward: float
    opp_reward: float
    scoreless: bool
    spawn_side: str  # "first_0" or "second_0" -- which name the trained agent held
    hit_breakdown: str = "unavailable"


def load_agent_model(ckpt_path: str, cfg: RunConfig, device):
    model = build_model(cfg).to(device)
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(payload.get("policy_state_dict", payload))
    model.eval()
    return model


@torch.no_grad()
def play_episode(model, opponent, cfg: RunConfig, device, spawn_agent_name: str,
                  render: bool = False, deterministic: bool = True):
    env = make_raw_env(cfg.env_kwargs)
    env.metadata = dict(env.metadata or {}, render_mode="human" if render else None)
    env.reset()
    opponent.reset()
    frame_stack_n = 4  # grayscale-stacked channels only; indicator channels appended separately
    stacker = FrameStacker(num_stack=frame_stack_n, size=cfg.obs_shape[1:])
    other_name = "second_0" if spawn_agent_name == "first_0" else "first_0"
    agent_idx = 0 if spawn_agent_name == "first_0" else 1
    use_indicator = cfg.wrapper_spec.get("agent_indicator", False)

    rewards = {spawn_agent_name: 0.0, other_name: 0.0}
    scoreless = True
    first_frame_seen = False

    for agent in env.agent_iter():
        obs, reward, term, trunc, info = env.last()
        rewards[agent] += reward
        if reward != 0:
            scoreless = False
        if term or trunc:
            action = None
        elif agent == spawn_agent_name:
            stacked = stacker.reset(obs) if not first_frame_seen else stacker.push(obs)
            first_frame_seen = True
            if use_indicator:
                stacked = append_agent_indicator(stacked, agent_idx)
            obs_t = torch.from_numpy(np.ascontiguousarray(stacked)).unsqueeze(0).to(device)
            action, _logp, _value = model.act(obs_t, deterministic=deterministic)
            action = int(action.item())
        else:
            ram = get_ram(env)
            action = opponent.act(observation=obs, ram=ram)
        env.step(action)

    env.close()
    return EpisodeResult(
        agent_reward=rewards[spawn_agent_name],
        opp_reward=rewards[other_name],
        scoreless=scoreless,
        spawn_side=spawn_agent_name,
    )


def evaluate_checkpoint(ckpt_path: str, cfg: RunConfig, device, n_episodes: int,
                         opponent_name: str = "heuristic", seed: int = 0):
    model = load_agent_model(ckpt_path, cfg, device)
    opponent_cls = BENCHMARKS[opponent_name]
    results = []
    for i in range(n_episodes):
        opponent = opponent_cls(seed=seed + i)
        spawn_side = "first_0" if i % 2 == 0 else "second_0"
        results.append(play_episode(model, opponent, cfg, device, spawn_side))

    diffs = [r.agent_reward - r.opp_reward for r in results]
    scoreless_rate = sum(r.scoreless for r in results) / len(results)
    left_n = sum(1 for r in results if r.spawn_side == "first_0")
    return {
        "checkpoint": ckpt_path,
        "opponent": opponent_name,
        "n_episodes": len(results),
        "mean_reward_diff": float(np.mean(diffs)),
        "std_reward_diff": float(np.std(diffs)),
        "scoreless_rate": scoreless_rate,
        "left_spawn_frac": left_n / len(results),
        "right_spawn_frac": 1 - left_n / len(results),
        "hit_breakdown": "unavailable (info dict does not expose direct/ricochet in stock combat_tank_v2)",
    }


def head_to_head(ckpt_a: str, ckpt_b: str, cfg: RunConfig, device, n_episodes: int = 10):
    model_a = load_agent_model(ckpt_a, cfg, device)
    model_b = load_agent_model(ckpt_b, cfg, device)

    use_indicator = cfg.wrapper_spec.get("agent_indicator", False)

    class _ModelAsOpponent:
        def __init__(self, model, agent_idx=1):
            self.model = model
            self._stacker = FrameStacker(num_stack=4, size=cfg.obs_shape[1:])
            self._first = True
            self._agent_idx = agent_idx

        def reset(self):
            self._first = True

        def act(self, observation=None, ram=None):
            stacked = self._stacker.reset(observation) if self._first else self._stacker.push(observation)
            self._first = False
            if use_indicator:
                stacked = append_agent_indicator(stacked, self._agent_idx)
            obs_t = torch.from_numpy(np.ascontiguousarray(stacked)).unsqueeze(0).to(device)
            action, _logp, _value = model_b.act(obs_t, deterministic=True)
            return int(action.item())

    results = []
    for i in range(n_episodes):
        opp = _ModelAsOpponent(model_b)
        spawn_side = "first_0" if i % 2 == 0 else "second_0"
        results.append(play_episode(model_a, opp, cfg, device, spawn_side))
    return results


def run_harness(ckpt_dir: str, cfg: RunConfig, device, triage_eps: int = 4,
                 thorough_eps: int = 15, top_k: int = 3):
    ckpts = sorted(glob.glob(os.path.join(ckpt_dir, "ckpt_*.pt")))
    if not ckpts:
        print(f"No checkpoints found in {ckpt_dir}")
        return []

    triage = []
    for c in ckpts:
        row = {}
        for opp_name in BENCHMARKS:
            row[opp_name] = evaluate_checkpoint(c, cfg, device, triage_eps, opp_name)
        combined = np.mean([row[o]["mean_reward_diff"] for o in BENCHMARKS])
        triage.append((c, combined, row))
    triage.sort(key=lambda t: t[1], reverse=True)
    top = triage[:top_k]

    print("\n=== TRIAGE (%d eps/opponent) ===" % triage_eps)
    for c, score, row in triage:
        print(f"  {os.path.basename(c)}: combined_diff={score:.3f}")

    print("\n=== THOROUGH (%d eps/opponent) on top %d ===" % (thorough_eps, len(top)))
    thorough_results = []
    for c, _score, _row in top:
        detail = {opp: evaluate_checkpoint(c, cfg, device, thorough_eps, opp) for opp in BENCHMARKS}
        thorough_results.append((c, detail))
        for opp, d in detail.items():
            print(f"  {os.path.basename(c)} vs {opp}: diff={d['mean_reward_diff']:.3f} "
                  f"scoreless={d['scoreless_rate']:.2f} L/R={d['left_spawn_frac']:.2f}/{d['right_spawn_frac']:.2f}")

    if len(top) >= 2:
        print("\n=== HEAD-TO-HEAD (leaders) ===")
        a, b = top[0][0], top[1][0]
        h2h = head_to_head(a, b, cfg, device, n_episodes=10)
        mean_diff = np.mean([r.agent_reward - r.opp_reward for r in h2h])
        print(f"  {os.path.basename(a)} vs {os.path.basename(b)}: mean_diff={mean_diff:.3f} (positive favors {os.path.basename(a)})")

    return thorough_results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--triage-episodes", type=int, default=4)
    ap.add_argument("--thorough-episodes", type=int, default=15)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--allow-unconfirmed-wrapper", action="store_true")
    ap.add_argument("--render", default=None, help="checkpoint path to render vs heuristic bot")
    args = ap.parse_args()

    cfg = RunConfig()
    if not args.allow_unconfirmed_wrapper:
        assert_wrapper_spec_confirmed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.render:
        model = load_agent_model(args.render, cfg, device)
        opp = BENCHMARKS["heuristic"]()
        result = play_episode(model, opp, cfg, device, "first_0", render=True)
        print(result)
        return

    run_harness(args.ckpt_dir, cfg, device, args.triage_episodes, args.thorough_episodes, args.top_k)


if __name__ == "__main__":
    main()
