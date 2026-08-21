"""
Plays one full episode (trained checkpoint vs heuristic bot, or two
checkpoints against each other) in a real, live pygame window via ALE's
render_mode="human" -- for watching the recovering policy directly, in real
time, rather than reviewing a recorded MP4 (scripts/render_video.py, which
remains the default/fallback path for headless environments).

Needs a reachable X/Wayland display (WSLg on Windows 11, a real X server, or
a real Linux desktop). If none is reachable this will raise a pygame/SDL
error immediately on the first render() call -- see the DISPLAY export note
in scripts/render_video.py's module docstring / the project's setup notes
for the WSLg case.

render_mode="human" must be passed into the ENV CONSTRUCTOR kwargs, not set
on env.metadata after the fact (verified empirically while building
render_video.py -- setting .metadata post-construction is silently ignored).
"""
import argparse
import time
from dataclasses import replace

import numpy as np
import torch

from config.env_config import RunConfig, assert_wrapper_spec_confirmed
from envs.factory import make_raw_env
from envs.preprocessing import FrameStacker, append_agent_indicator
from eval.benchmarks import BENCHMARKS, get_ram
from training.ppo import build_model
from training.fixed_opponent import FixedRandomOpponentCollector
from training.recurrent_ppo import build_recurrent_model
from training.recurrent_ppo_v3 import build_v3_model


@torch.no_grad()
def play_recurrent_live(ckpt_path, cfg, device, fps=60, max_steps=None,
                        deterministic=True, seed=900000):
    """Live recurrent match using the exact training collector/timing path."""
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    if payload.get("model_type") == "factorized_recurrent_gru_v3":
        model = build_v3_model(cfg).to(device)
    else:
        model = build_recurrent_model(cfg).to(device)
    model.load_state_dict(payload.get("policy_state_dict", payload))
    model.eval()
    live_cfg = replace(cfg, env_kwargs=dict(cfg.env_kwargs, render_mode="human"))
    collector = FixedRandomOpponentCollector(
        live_cfg, num_games=1, seed=seed, randomize_live_side=True)
    obs = collector.reset(seed=seed)
    state = model.initial_state(1, device)
    frame_period = 1.0 / fps
    next_tick = time.perf_counter()
    decisions = 0
    try:
        while max_steps is None or decisions < max_steps:
            x = torch.from_numpy(np.ascontiguousarray(obs)).to(device)
            action, _, _, next_state = model.act(x, state, deterministic=deterministic)
            result = collector.step(action.cpu().numpy())
            decisions += 1
            done = bool(result.dones[0])
            state = (model.initial_state(1, device) if done else next_state)
            obs = result.observations
            now = time.perf_counter()
            if next_tick > now:
                time.sleep(next_tick - now)
            next_tick = max(next_tick + frame_period, time.perf_counter())
            if done:
                break
    finally:
        collector.close()
    return decisions


@torch.no_grad()
def play_live(ckpt_path, cfg, device, opponent_name="heuristic",
              spawn_agent_name="first_0", fps=60, max_steps=None):
    model = build_model(cfg).to(device)
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(payload.get("policy_state_dict", payload))
    model.eval()

    opponent = BENCHMARKS[opponent_name](seed=0)

    env = make_raw_env(dict(cfg.env_kwargs, render_mode="human"))
    env.reset()
    opponent.reset()

    frame_stack_n = 4
    stacker = FrameStacker(num_stack=frame_stack_n, size=cfg.obs_shape[1:])
    other_name = "second_0" if spawn_agent_name == "first_0" else "first_0"
    agent_idx = 0 if spawn_agent_name == "first_0" else 1
    use_indicator = cfg.wrapper_spec.get("agent_indicator", False)
    first_frame_seen = False

    frame_period = 1.0 / fps
    n_steps = 0
    next_tick = time.perf_counter()

    for agent in env.agent_iter():
        obs, reward, term, trunc, info = env.last()

        # explicit render() every step: relies on the underlying
        # ParallelAtariEnv's render_mode="human" path (pygame blit + flip),
        # called defensively rather than assuming parallel_to_aec_wrapper's
        # internal cadence alone keeps the window live.
        env.render()
        now = time.perf_counter()
        sleep_for = next_tick - now
        if sleep_for > 0:
            time.sleep(sleep_for)
        next_tick = max(next_tick + frame_period, time.perf_counter())
        n_steps += 1

        if term or trunc:
            action = None
        elif agent == spawn_agent_name:
            stacked = stacker.reset(obs) if not first_frame_seen else stacker.push(obs)
            first_frame_seen = True
            if use_indicator:
                stacked = append_agent_indicator(stacked, agent_idx)
            obs_t = torch.from_numpy(np.ascontiguousarray(stacked)).unsqueeze(0).to(device)
            action, _logp, _value = model.act(obs_t, deterministic=True)
            action = int(action.item())
        else:
            ram = get_ram(env)
            action = opponent.act(observation=obs, ram=ram)
        env.step(action)

        if max_steps and n_steps >= max_steps:
            break

    env.close()
    return n_steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/latest.pt")
    ap.add_argument("--opponent", default="heuristic", choices=list(BENCHMARKS.keys()))
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--max-steps", type=int, default=None,
                     help="cap agent-decision steps (episodes run ~8181 steps "
                          "natively); omit for a full episode")
    ap.add_argument("--allow-unconfirmed-wrapper", action="store_true")
    ap.add_argument("--device", default=None,
                     help="force a device (e.g. 'cpu') to avoid GPU contention "
                     "with a concurrently-running training process")
    ap.add_argument("--stochastic", action="store_true",
                    help="sample the recurrent policy instead of using argmax")
    args = ap.parse_args()

    cfg = RunConfig()
    if not args.allow_unconfirmed_wrapper:
        assert_wrapper_spec_confirmed()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    payload = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if payload.get("model_type") in ("recurrent_gru",
                                      "factorized_recurrent_gru_v3"):
        print(f"Opening recurrent live match (checkpoint={args.ckpt}, "
              "opponent=random)...")
        n = play_recurrent_live(args.ckpt, cfg, device, fps=args.fps,
                                max_steps=args.max_steps,
                                deterministic=not args.stochastic)
        print(f"Episode finished after {n} policy decisions.")
        return

    print(f"Opening live window ({cfg.obs_shape}, checkpoint={args.ckpt}, "
          f"opponent={args.opponent}, fps={args.fps})...")
    n = play_live(args.ckpt, cfg, device, opponent_name=args.opponent,
                  fps=args.fps, max_steps=args.max_steps)
    print(f"Episode finished after {n} agent-decision steps.")


if __name__ == "__main__":
    main()
