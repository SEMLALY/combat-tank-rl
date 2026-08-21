"""Measure a recurrent V3 checkpoint separately on both spawn sides."""
import argparse
import json
import os

import numpy as np
import torch

from config.env_config import RunConfig
from training.fixed_opponent import FixedRandomOpponentCollector
from training.opponents import opponent_action_fn
from training.recurrent_ppo_v3 import build_v3_model


@torch.no_grad()
def evaluate_side(model, cfg, device, seeds, opponent, side):
    opponent_fn = (None if opponent == "random" else
                   opponent_action_fn(opponent, 91_000))
    collector = FixedRandomOpponentCollector(
        cfg, len(seeds), seed=0, randomize_live_side=False,
        opponent_action_fn=opponent_fn)
    # Diagnostic-only fixed assignment; normal training/evaluation continues
    # to randomize sides through the collector's standard method.
    collector._choose_side = lambda _i: side
    obs = np.stack([collector._reset_game(i, seed=s)
                    for i, s in enumerate(seeds)])
    state = model.initial_state(len(seeds), device)
    totals = np.zeros(len(seeds), np.float32)
    scored = np.zeros(len(seeds), bool)
    finished = np.zeros(len(seeds), bool)
    try:
        while not finished.all():
            x = torch.from_numpy(np.ascontiguousarray(obs)).to(device)
            actions, _, _, next_state = model.act(x, state, deterministic=False)
            result = collector.step(actions.cpu().numpy())
            active = ~finished
            rewards = result.environment_rewards.astype(np.float32)
            totals[active] += rewards[active]
            scored[active] |= rewards[active] != 0
            done = result.dones.astype(bool)
            finished |= done & active
            state = next_state * torch.from_numpy((~done).astype(np.float32)).to(device).unsqueeze(1)
            obs = result.observations
    finally:
        collector.close()
    return {
        "episodes": len(seeds),
        "mean_return": float(totals.mean()),
        "win_rate": float((totals > 0).mean()),
        "loss_rate": float((totals < 0).mean()),
        "draw_rate": float(((totals == 0) & scored).mean()),
        "scoreless_rate": float(((totals == 0) & ~scored).mean()),
    }


def aggregate(parts):
    total = sum(part["episodes"] for part in parts)
    return {"episodes": total, **{
        key: sum(part[key] * part["episodes"] for part in parts) / total
        for key in ("mean_return", "win_rate", "loss_rate", "draw_rate",
                    "scoreless_rate")}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--seed-start", type=int, default=2_300_000)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    cfg = RunConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = build_v3_model(cfg).to(device)
    model.load_state_dict(payload["policy_state_dict"])
    model.eval()
    partial = args.output + ".partial"
    report = json.load(open(partial)) if os.path.exists(partial) else {}
    all_seeds = list(range(args.seed_start, args.seed_start + args.episodes))
    for side in ("first_0", "second_0"):
        report.setdefault(side, {})
        for opponent in ("random", "aggressive", "passive", "cyclic"):
            existing = report[side].get(opponent)
            completed = int(existing["episodes"]) if existing else 0
            for start in range(completed, args.episodes, args.batch_size):
                part = evaluate_side(model, cfg, device,
                                     all_seeds[start:start+args.batch_size],
                                     opponent, side)
                existing = aggregate([existing, part]) if existing else part
                report[side][opponent] = existing
                with open(partial, "w") as handle:
                    json.dump(report, handle)
                print(json.dumps({"event": "side_progress", "side": side,
                                  "opponent": opponent,
                                  "episodes": existing["episodes"]}), flush=True)
    summary = {}
    for side, suite in report.items():
        summary[side] = {key: sum(x[key] for x in suite.values()) / len(suite)
                         for key in ("mean_return", "win_rate", "loss_rate",
                                     "draw_rate", "scoreless_rate")}
    final = {"checkpoint": args.checkpoint, "episodes_per_opponent": args.episodes,
             "suite": report, "summary": summary}
    with open(args.output, "w") as handle:
        json.dump(final, handle, indent=2)
    os.remove(partial)
    print(json.dumps({"event": "side_evaluation", **final}), flush=True)


if __name__ == "__main__":
    main()
