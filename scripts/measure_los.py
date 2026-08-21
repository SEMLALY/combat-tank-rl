"""
Diagnostic (not part of the training pipeline, does not touch training):
measures line-of-sight (LOS) frequency between the two tanks under the live
training config (has_maze=True, is_invisible=False, billiard_hit=False),
comparing random-vs-random play against the current training checkpoint
playing against itself (read-only checkpoint load).

LOS signal: pixel-geometry, not RAM-diff. Tank and wall colors are known
exactly (measured directly from rendered frames: tank A [111,111,225],
tank B [198,111,193], wall/obstacle/border [238,209,128], all against a
[94,121,26] background) -- centroid of each tank's color mask, then a
sampled line between the two centroids checked against a wall-color mask.
This is a much stronger signal than the RAM-diff proxies used elsewhere in
this project: it is literal pixel geometry, not indirect inference from
undocumented RAM semantics. Validated against both real gameplay frames and
synthetic known-clear/known-blocked segments (see the diagnosis report) --
confidence is high for whether a wall pixel sits on the line, lower only in
the sense that a low, thin obstacle corner could theoretically be missed
between two adjacent sample points; n_samples=200 over an ~160px-wide frame
oversamples enough that this is not a practical concern.
"""
import argparse
import json
import time

import cv2
import numpy as np
import torch

from config.env_config import RunConfig
from envs.factory import make_raw_env
from envs.preprocessing import FrameStacker, append_agent_indicator
from eval.benchmarks import RandomBenchmark
from training.ppo import build_model

TANK_A_COLOR = np.array([111, 111, 225])
TANK_B_COLOR = np.array([198, 111, 193])
WALL_COLOR = np.array([238, 209, 128])


def find_centroid(frame, color, tol=10):
    # cv2.inRange is a compiled loop, much faster than a numpy boolean
    # comparison + np.where for repeated per-frame calls.
    lo = np.clip(color - tol, 0, 255).astype(np.uint8)
    hi = np.clip(color + tol, 0, 255).astype(np.uint8)
    mask = cv2.inRange(frame, lo, hi)
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    return (float(xs.mean()), float(ys.mean()))


def has_los(frame, pt_a, pt_b, wall_color=WALL_COLOR, tol=10, n_samples=200, thickness=1):
    """Vectorized: dilate the wall mask once (folds the thickness check into
    a single fast op) then sample all n_samples line points at once via
    fancy indexing, instead of a Python-level double loop (was the actual
    bottleneck -- ~5.5 min/episode before this, unusable for hundreds of
    episodes; this version is ~50-100x faster with identical semantics)."""
    lo = np.clip(wall_color - tol, 0, 255).astype(np.uint8)
    hi = np.clip(wall_color + tol, 0, 255).astype(np.uint8)
    wall_mask = cv2.inRange(frame, lo, hi)
    if thickness > 0:
        k = 2 * thickness + 1
        wall_mask = cv2.dilate(wall_mask, np.ones((k, k), np.uint8))
    h, w = wall_mask.shape
    x0, y0 = pt_a
    x1, y1 = pt_b
    t = np.linspace(0, 1, n_samples)
    xs = np.clip(np.round(x0 + (x1 - x0) * t).astype(int), 0, w - 1)
    ys = np.clip(np.round(y0 + (y1 - y0) * t).astype(int), 0, h - 1)
    return not wall_mask[ys, xs].any()


def los_windows(los_flags):
    """Given a per-step boolean list, return list of contiguous True-run lengths."""
    windows = []
    cur = 0
    for f in los_flags:
        if f:
            cur += 1
        elif cur > 0:
            windows.append(cur)
            cur = 0
    if cur > 0:
        windows.append(cur)
    return windows


def run_episode_random(env_kwargs, seed, max_steps=8181):
    env = make_raw_env(dict(env_kwargs, render_mode="rgb_array"))
    env.reset(seed=seed)
    a, b = RandomBenchmark(seed=seed), RandomBenchmark(seed=seed + 1000)
    a.reset(); b.reset()
    los_flags = []
    n_steps = 0
    for agent in env.agent_iter():
        obs, reward, term, trunc, info = env.last()
        frame = np.asarray(env.render())
        pa, pb = find_centroid(frame, TANK_A_COLOR), find_centroid(frame, TANK_B_COLOR)
        if pa is not None and pb is not None:
            los_flags.append(has_los(frame, pa, pb))
        action = None if (term or trunc) else (a if agent == "first_0" else b).act()
        env.step(action)
        if agent == "first_0":
            n_steps += 1
        if n_steps >= max_steps:
            break
    env.close()
    return los_flags


@torch.no_grad()
def run_episode_selfplay(env_kwargs, model, cfg, device, seed, max_steps=8181):
    env = make_raw_env(dict(env_kwargs, render_mode="rgb_array"))
    env.reset(seed=seed)
    stacker_a = FrameStacker(num_stack=4, size=cfg.obs_shape[1:])
    stacker_b = FrameStacker(num_stack=4, size=cfg.obs_shape[1:])
    use_indicator = cfg.wrapper_spec.get("agent_indicator", False)
    first_a = first_b = True
    los_flags = []
    n_steps = 0
    for agent in env.agent_iter():
        obs, reward, term, trunc, info = env.last()
        frame = np.asarray(env.render())
        pa, pb = find_centroid(frame, TANK_A_COLOR), find_centroid(frame, TANK_B_COLOR)
        if pa is not None and pb is not None:
            los_flags.append(has_los(frame, pa, pb))

        if term or trunc:
            action = None
        elif agent == "first_0":
            stacked = stacker_a.reset(obs) if first_a else stacker_a.push(obs)
            first_a = False
            if use_indicator:
                stacked = append_agent_indicator(stacked, 0)
            obs_t = torch.from_numpy(np.ascontiguousarray(stacked)).unsqueeze(0).to(device)
            action, _lp, _v = model.act(obs_t, deterministic=True)
            action = int(action.item())
        else:
            stacked = stacker_b.reset(obs) if first_b else stacker_b.push(obs)
            first_b = False
            if use_indicator:
                stacked = append_agent_indicator(stacked, 1)
            obs_t = torch.from_numpy(np.ascontiguousarray(stacked)).unsqueeze(0).to(device)
            action, _lp, _v = model.act(obs_t, deterministic=True)
            action = int(action.item())
        env.step(action)
        if agent == "first_0":
            n_steps += 1
        if n_steps >= max_steps:
            break
    env.close()
    return los_flags


def summarize(all_los_flags, label):
    total_steps = sum(len(f) for f in all_los_flags)
    total_los_steps = sum(sum(f) for f in all_los_flags)
    all_windows = []
    n_zero_episodes = 0
    for f in all_los_flags:
        w = los_windows(f)
        all_windows.extend(w)
        if not w:
            n_zero_episodes += 1
    n_episodes = len(all_los_flags)
    result = {
        "label": label,
        "n_episodes": n_episodes,
        "total_steps": total_steps,
        "los_step_frac": total_los_steps / total_steps if total_steps else 0.0,
        "n_zero_los_episodes": n_zero_episodes,
        "frac_zero_los_episodes": n_zero_episodes / n_episodes if n_episodes else 0.0,
        "n_windows": len(all_windows),
        "window_mean": float(np.mean(all_windows)) if all_windows else 0.0,
        "window_median": float(np.median(all_windows)) if all_windows else 0.0,
        "window_max": int(np.max(all_windows)) if all_windows else 0,
        "windows_per_episode": len(all_windows) / n_episodes if n_episodes else 0.0,
    }
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["random", "selfplay"], required=True)
    ap.add_argument("--n-episodes", type=int, default=10)
    ap.add_argument("--ckpt", default="checkpoints/latest.pt")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = RunConfig()
    env_kwargs = dict(has_maze=True, is_invisible=False, billiard_hit=False)

    model = None
    device = None
    if args.mode == "selfplay":
        device = torch.device(args.device)
        model = build_model(cfg).to(device)
        payload = torch.load(args.ckpt, map_location=device, weights_only=False)
        model.load_state_dict(payload.get("policy_state_dict", payload))
        model.eval()
        print(f"loaded checkpoint step={payload.get('step')}, evaluating self-play read-only "
              f"(does not touch the live training process)", flush=True)

    all_los_flags = []
    t0 = time.time()
    for i in range(args.n_episodes):
        seed = args.seed_offset + i
        if args.mode == "random":
            flags = run_episode_random(env_kwargs, seed)
        else:
            flags = run_episode_selfplay(env_kwargs, model, cfg, device, seed)
        all_los_flags.append(flags)
        print(f"[{args.mode}] episode {i} (seed={seed}) done, {len(flags)} steps, "
              f"{sum(flags)} LOS steps, elapsed={time.time()-t0:.1f}s", flush=True)

    result = summarize(all_los_flags, args.mode)
    print("\n" + json.dumps(result, indent=2))
    if args.out:
        with open(args.out, "a") as f:
            f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
