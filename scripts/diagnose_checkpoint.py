"""
Single-checkpoint health check: entropy, per-layer "would-have-died-under-
plain-ReLU" fraction (negative-pre-activation fraction -- the direct
recurrence check for the dead-ReLU cascade fixed this session), and
unique-argmax-action count, all against a fixed, reproducible 200-observation
batch (same seed every call -- comparable across checkpoints over time).

Uses the CURRENT live architecture (training.ppo.build_model, LeakyReLU) and
the CURRENT env config (billiard_hit=False), unlike scripts/entropy_timeline.py
which deliberately used the old pre-fix ReLU architecture to diagnose what
actually happened during the dead run. This script is for ongoing monitoring
of the resumed run, not historical forensics.

Usage:
    python scripts/diagnose_checkpoint.py --ckpt checkpoints/latest.pt \
        --append-log checkpoints/diagnostic_log.jsonl
"""
import argparse
import json
import time

import numpy as np
import torch
from torch.distributions import Categorical

from config.env_config import RunConfig
from envs.factory import make_raw_env
from envs.preprocessing import FrameStacker, append_agent_indicator
from training.ppo import build_model, mask_invalid_logits

MEANINGS = ["NOOP", "FIRE", "UP", "RIGHT", "LEFT", "DOWN", "UPRIGHT", "UPLEFT",
            "DOWNRIGHT", "DOWNLEFT", "UPFIRE", "RIGHTFIRE", "LEFTFIRE", "DOWNFIRE",
            "UPRIGHTFIRE", "UPLEFTFIRE", "DOWNRIGHTFIRE", "DOWNLEFTFIRE"]


def build_fixed_obs_batch(cfg: RunConfig, n_frames: int = 200, seed: int = 0):
    """Deterministic, reproducible observation batch under the CURRENT env
    config -- same seed every call, so results are comparable across every
    periodic check of this resumed run."""
    rng = np.random.RandomState(seed)
    env = make_raw_env(cfg.env_kwargs)
    env.reset(seed=seed)
    stacker = FrameStacker(num_stack=4, size=cfg.obs_shape[1:])
    use_indicator = cfg.wrapper_spec.get("agent_indicator", False)
    first = True
    frames = []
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
            action = int(rng.randint(0, 18))
        else:
            action = int(rng.randint(0, 18))
        env.step(action)
        if len(frames) >= n_frames:
            break
    env.close()
    batch = np.stack(frames[:n_frames])
    return torch.from_numpy(np.ascontiguousarray(batch))


@torch.no_grad()
def diagnose(ckpt_path: str, cfg: RunConfig, device):
    model = build_model(cfg).to(device)
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(payload.get("policy_state_dict", payload))
    model.eval()
    step = payload.get("step", None)

    obs_batch = build_fixed_obs_batch(cfg).to(device)
    x = obs_batch
    if x.dtype == torch.uint8:
        x = model.normalize_input(x)  # reuse the model's own normalization,
        # never a second hand-copied version -- see NatureCNNActorCritic.normalize_input

    # replicate model.conv/trunk_fc forward manually to read pre-activations
    conv = model.conv
    pre1 = conv[0](x)
    h1 = conv[1](pre1)
    pre2 = conv[2](h1)
    h2 = conv[3](pre2)
    pre3 = conv[4](h2)
    h3 = conv[5](pre3)
    flat = conv[6](h3)
    fc_pre = model.trunk_fc[0](flat)
    feats = model.trunk_fc[1](fc_pre)
    logits = mask_invalid_logits(model.policy_head(feats))

    def neg_frac(pre):
        # fraction of units that would be exactly zero (dead) under plain
        # ReLU -- the direct "is the old cascade recurring" signal now that
        # LeakyReLU keeps them technically alive but attenuated
        return (pre <= 0).float().mean().item()

    dist = Categorical(logits=logits)
    entropy = dist.entropy()
    argmax_actions = dist.probs.argmax(dim=-1)
    hist = np.bincount(argmax_actions.cpu().numpy(), minlength=18)

    result = {
        "timestamp_unix": time.time(),
        "checkpoint": ckpt_path,
        "step": step,
        "entropy_mean": entropy.mean().item(),
        "entropy_std": entropy.std().item(),
        "top_prob_mean": dist.probs.max(dim=-1).values.mean().item(),
        "relu_would_be_dead_frac": {
            "conv1": neg_frac(pre1),
            "conv2": neg_frac(pre2),
            "conv3": neg_frac(pre3),
            "trunk_fc": neg_frac(fc_pre),
        },
        "unique_argmax_actions": int((hist > 0).sum()),
        "argmax_action_hist": {MEANINGS[i]: int(hist[i]) for i in range(18) if hist[i] > 0},
        "policy_logits": {
            "mean": logits.mean().item(),
            "std": logits.std().item(),
            "absmax": logits.abs().max().item(),
        },
        "trunk_fc_feats": {
            "mean": feats.mean().item(),
            "std": feats.std().item(),
            "absmax": feats.abs().max().item(),
        },
    }
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/latest.pt")
    ap.add_argument("--append-log", default=None,
                     help="path to a .jsonl file to append this result to")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = RunConfig()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    result = diagnose(args.ckpt, cfg, device)

    print(json.dumps(result, indent=2))

    if args.append_log:
        with open(args.append_log, "a") as f:
            f.write(json.dumps(result) + "\n")
        print(f"\nappended to {args.append_log}")


if __name__ == "__main__":
    main()
