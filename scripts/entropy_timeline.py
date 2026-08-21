"""
Diagnostic (not part of the training pipeline): reconstructs policy entropy
and per-layer dead-unit fraction across the ENTIRE 37M-step training run by
replaying training/opponent_pool.py's snapshots (saved every 5 PPO updates,
never rotated -- unlike checkpoints/ which keeps only the last 5) through a
fixed, shared batch of real observations.

Uses the ORIGINAL plain-ReLU architecture (the one actually running for all
of these 37M steps), not the post-fix LeakyReLU version in training/ppo.py,
because the point is to see what the deployed network actually did over
training, not how the fixed version would have behaved retroactively.
"""
import glob
import os
import re

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from config.env_config import RunConfig
from envs.factory import make_raw_env
from envs.preprocessing import FrameStacker, append_agent_indicator

MEANINGS = ["NOOP", "FIRE", "UP", "RIGHT", "LEFT", "DOWN", "UPRIGHT", "UPLEFT",
            "DOWNRIGHT", "DOWNLEFT", "UPFIRE", "RIGHTFIRE", "LEFTFIRE", "DOWNFIRE",
            "UPRIGHTFIRE", "UPLEFTFIRE", "DOWNRIGHTFIRE", "DOWNLEFTFIRE"]


def _conv_out_size(h, w):
    def c(size, kernel, stride):
        return (size - kernel) // stride + 1
    h = c(c(c(h, 8, 4), 4, 2), 3, 1)
    w = c(c(c(w, 8, 4), 4, 2), 3, 1)
    return h * w * 64


class OriginalReLUActorCritic(nn.Module):
    """Exact copy of training/ppo.py's NatureCNNActorCritic as it existed
    for all 37M steps of this run, before the LeakyReLU fix -- needed to
    measure what the deployed network actually did, not the fixed version."""

    def __init__(self, in_channels, n_actions, h=84, w=84):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),
            nn.Flatten(),
        )
        flat = _conv_out_size(h, w)
        self.trunk_fc = nn.Sequential(nn.Linear(flat, 512), nn.ReLU())
        self.policy_head = nn.Linear(512, n_actions)
        self.value_head = nn.Linear(512, 1)

    def forward(self, x):
        if x.dtype == torch.uint8:
            x = x.float() / 255.0
        h1 = self.conv[1](self.conv[0](x))
        h2 = self.conv[3](self.conv[2](h1))
        h3 = self.conv[5](self.conv[4](h2))
        flat = self.conv[6](h3)
        fc_pre = self.trunk_fc[0](flat)
        feats = self.trunk_fc[1](fc_pre)
        logits = self.policy_head(feats)
        value = self.value_head(feats).squeeze(-1)
        dead = {
            "conv1_relu": (h1 == 0).float().mean().item(),
            "conv2_relu": (h2 == 0).float().mean().item(),
            "conv3_relu": (h3 == 0).float().mean().item(),
            "trunk_fc_relu": (feats == 0).float().mean().item(),
        }
        return logits, value, dead


def build_fixed_obs_batch(cfg: RunConfig, n_frames: int = 200, seed: int = 0):
    """A fixed, diverse set of real (stacked+indicator) observations, built
    once via a scripted action cycle (not the policy under test), so every
    checkpoint is scored against the exact same inputs -- isolates 'how does
    this network's output vary with input' from 'what trajectory did this
    particular policy take'."""
    rng = np.random.RandomState(seed)
    env = make_raw_env(cfg.env_kwargs)
    env.reset(seed=seed)
    stacker = FrameStacker(num_stack=4, size=cfg.obs_shape[1:])
    use_indicator = cfg.wrapper_spec.get("agent_indicator", False)
    first = True
    frames = []
    action_cycle = list(range(18))
    i = 0
    for agent in env.agent_iter():
        obs, reward, term, trunc, info = env.last()
        if term or trunc:
            action = None
        elif agent == "first_0":
            stacked = stacker.reset(obs) if first else stacker.push(obs)
            first = False
            if use_indicator:
                stacked = append_agent_indicator(stacked, 0)
            frames.append(stacked.copy())
            action = int(rng.choice(action_cycle))
        else:
            action = int(rng.randint(0, 18))
        env.step(action)
        if len(frames) >= n_frames:
            break
        i += 1
    env.close()
    batch = np.stack(frames[:n_frames])
    return torch.from_numpy(np.ascontiguousarray(batch))


def snapshot_steps(snapshots_dir: str, lineage: str = "lineage_0"):
    paths = glob.glob(os.path.join(snapshots_dir, f"snap_{lineage}_*.pt"))
    out = []
    for p in paths:
        m = re.search(r"_(\d+)\.pt$", p)
        if m:
            out.append((int(m.group(1)), p))
    return sorted(out)


def evaluate_snapshot(path, obs_batch, cfg: RunConfig, device):
    model = OriginalReLUActorCritic(cfg.obs_shape[0], cfg.n_actions,
                                     cfg.obs_shape[1], cfg.obs_shape[2]).to(device)
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        logits, value, dead = model.forward(obs_batch.to(device))
        dist = Categorical(logits=logits)
        entropy = dist.entropy()
        argmax_actions = dist.probs.argmax(dim=-1)
    hist = np.bincount(argmax_actions.cpu().numpy(), minlength=18)
    return {
        "entropy_mean": entropy.mean().item(),
        "entropy_std": entropy.std().item(),
        "top_prob_mean": dist.probs.max(dim=-1).values.mean().item(),
        "dead": dead,
        "action_hist": hist,
        "unique_argmax_actions": int((hist > 0).sum()),
    }


def pick_subset(steps, targets):
    """Nearest available snapshot to each requested target step."""
    out = []
    for t in targets:
        nearest = min(steps, key=lambda s: abs(s[0] - t))
        if nearest not in out:
            out.append(nearest)
    return out


if __name__ == "__main__":
    cfg = RunConfig()
    device = torch.device("cpu")
    snap_dir = "checkpoints/opponent_snapshots"

    print("building fixed evaluation observation batch...")
    obs_batch = build_fixed_obs_batch(cfg, n_frames=200, seed=0)
    print("obs_batch:", obs_batch.shape, obs_batch.dtype)

    steps = snapshot_steps(snap_dir)
    print(f"found {len(steps)} snapshots spanning {steps[0][0]} .. {steps[-1][0]}")

    targets = [15360, 250_000, 500_000, 1_000_000, 2_000_000, 3_000_000,
               5_000_000, 7_500_000, 10_000_000, 15_000_000, 20_000_000,
               25_000_000, 30_000_000, 35_000_000, steps[-1][0]]
    subset = pick_subset(steps, targets)

    print(f"\n{'step':>10s} {'entropy':>8s} {'top_p':>7s} {'d_c1':>6s} {'d_c2':>6s} "
          f"{'d_c3':>6s} {'d_fc':>6s} {'uniq_act':>9s}  top argmax actions")
    rows = []
    for step, path in subset:
        r = evaluate_snapshot(path, obs_batch, cfg, device)
        d = r["dead"]
        top3_idx = np.argsort(-r["action_hist"])[:3]
        top3 = [(MEANINGS[i], int(r["action_hist"][i])) for i in top3_idx if r["action_hist"][i] > 0]
        print(f"{step:10d} {r['entropy_mean']:8.4f} {r['top_prob_mean']:7.3f} "
              f"{d['conv1_relu']:6.3f} {d['conv2_relu']:6.3f} {d['conv3_relu']:6.3f} "
              f"{d['trunk_fc_relu']:6.3f} {r['unique_argmax_actions']:9d}  {top3}")
        rows.append((step, r))

    print(f"\nreference: ln(18) = {np.log(18):.4f} (max entropy if all 18 actions equally likely)")
    print(f"ln(6) = {np.log(6):.4f} (max entropy if only the ~6 functionally-distinct "
          f"actions -- NOOP-class/FIRE/LEFT/RIGHT/LEFTFIRE/RIGHTFIRE -- are equally likely)")

    import json
    out_path = "/tmp/claude-1000/-home-youssef-combat-tank-rl/8fd12d29-e8d4-4ac8-b297-544e5d5000cc/scratchpad/entropy_timeline.json"
    with open(out_path, "w") as f:
        json.dump([
            {"step": step, "entropy_mean": r["entropy_mean"], "entropy_std": r["entropy_std"],
             "top_prob_mean": r["top_prob_mean"], "dead": r["dead"],
             "action_hist": r["action_hist"].tolist(), "unique_argmax_actions": r["unique_argmax_actions"]}
            for step, r in rows
        ], f, indent=2)
    print(f"\nwrote {out_path}")
