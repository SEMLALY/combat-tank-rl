"""
Diagnostic (not part of the training pipeline): can PPO's own update rule,
in isolation, actually convert reward into state-conditioned behavior at
all -- on the easiest possible case (a small FIXED batch, repeatedly
optimized, no new exploration needed)?

Collects one batch of real transitions (mix of scoring and non-scoring
steps) from the fixed-random-opponent collector, then repeatedly calls
ppo_update on that SAME fixed batch (not fresh rollouts) and checks:
  1. policy loss falls over repeated updates
  2. logits become more observation-dependent (rising per-action logit std
     across the batch, rising mean pairwise JS divergence)
  3. actions that were actually followed by nonzero reward gain probability
     in their own state (mean log-prob of rewarded (state, action) pairs
     should rise; unrewarded pairs should not rise as much, or should fall)

If this fails (loss doesn't fall, or logits stay flat, or rewarded actions
don't gain probability), the problem is in PPO bookkeeping / gradients /
normalization / model features -- not sparse exploration, since exploration
is not needed here at all (the batch is fixed).
"""
import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from config.env_config import RunConfig
from training.fixed_opponent import FixedRandomOpponentCollector
from training.ppo import PPOHyperparams, build_model, compute_gae, ppo_update


def collect_fixed_batch(cfg, device, num_games=8, n_steps=256, seed=0):
    """One rollout (fresh model, so exploration is close to uniform-random,
    maximizing the chance of collecting both scoring and non-scoring
    transitions), fixed and reused for every subsequent update."""
    torch.manual_seed(seed)
    model = build_model(cfg).to(device)
    collector = FixedRandomOpponentCollector(cfg, num_games=num_games, seed=seed,
                                              randomize_live_side=True)
    obs = collector.reset(seed=seed)
    obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf = [], [], [], [], [], []
    with torch.no_grad():
        for _ in range(n_steps):
            obs_t = torch.from_numpy(np.ascontiguousarray(obs)).to(device)
            action, logp, value = model.act(obs_t)
            result = collector.step(action.cpu().numpy())
            obs_buf.append(obs_t)
            act_buf.append(action)
            logp_buf.append(logp)
            rew_buf.append(torch.from_numpy(result.rewards).to(device))
            done_buf.append(torch.from_numpy(result.dones).to(device))
            val_buf.append(value)
            obs = result.observations
        last_value = model.act(torch.from_numpy(np.ascontiguousarray(obs)).to(device))[2]
    collector.close()

    n_nonzero = sum((r != 0).sum().item() for r in rew_buf)
    total = n_steps * num_games
    print(f"collected fixed batch: {total} transitions, {n_nonzero} with nonzero reward "
          f"({n_nonzero/total*100:.2f}%)")

    return model, {
        "obs": torch.cat(obs_buf), "actions": torch.cat(act_buf),
        "logp": torch.cat(logp_buf),
        "rewards": torch.stack(rew_buf), "dones": torch.stack(done_buf),
        "values": torch.stack(val_buf), "last_value": last_value,
    }, n_nonzero


def run_overfit(model, batch, hp, n_updates=200, lr=None, device="cpu"):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr or hp.lr)
    advantages, returns = compute_gae(batch["rewards"], batch["values"], batch["dones"],
                                       batch["last_value"], hp.gamma, hp.gae_lambda)
    obs = batch["obs"]
    actions = batch["actions"]
    logp_old = batch["logp"]
    adv_flat = advantages.reshape(-1)
    adv_norm = (adv_flat - adv_flat.mean()) / (adv_flat.std() + 1e-8)
    ret_flat = returns.reshape(-1)
    val_flat = batch["values"].reshape(-1)

    # Reward sign alone is NOT the PPO policy target: GAE propagates credit
    # backward and the batch-normalized advantage is what ppo_update uses.
    # A negative-reward/negative-advantage action should lose probability.
    rewarded_mask = (batch["rewards"].reshape(-1) != 0)
    positive_adv_mask = adv_norm > 0
    negative_adv_mask = adv_norm < 0
    reward_values = batch["rewards"].reshape(-1)[rewarded_mask]
    print(f"rewarded transitions in batch: {rewarded_mask.sum().item()} / {rewarded_mask.numel()} "
          f"values={reward_values.detach().cpu().tolist()}")

    with torch.no_grad():
        initial_logits, _ = model.forward(obs)
        initial_logp = torch.distributions.Categorical(logits=initial_logits).log_prob(actions)

    history = []
    for u in range(n_updates):
        metrics = ppo_update(model, optimizer, obs, actions, logp_old,
                              adv_flat, ret_flat, val_flat, hp)
        with torch.no_grad():
            logits, _ = model.forward(obs)
            dist = torch.distributions.Categorical(logits=logits)
            cur_logp = dist.log_prob(actions)
            delta_logp = cur_logp - initial_logp
            advantage_alignment = (adv_norm * delta_logp).mean().item()
        mean_logp_rewarded = cur_logp[rewarded_mask].mean().item() if rewarded_mask.any() else float("nan")
        mean_logp_unrewarded = cur_logp[~rewarded_mask].mean().item()
        mean_delta_positive_adv = delta_logp[positive_adv_mask].mean().item()
        mean_delta_negative_adv = delta_logp[negative_adv_mask].mean().item()
        history.append({
            "update": u, "loss": metrics["loss"], "policy_loss": metrics["policy_loss"],
            "value_loss": metrics["value_loss"], "entropy": metrics["entropy"],
            "mean_logp_rewarded_actions": mean_logp_rewarded,
            "mean_logp_unrewarded_actions": mean_logp_unrewarded,
            "advantage_alignment": advantage_alignment,
            "mean_delta_logp_positive_adv": mean_delta_positive_adv,
            "mean_delta_logp_negative_adv": mean_delta_negative_adv,
        })
        if u % max(1, n_updates // 10) == 0 or u == n_updates - 1:
            print(f"  update {u:4d}: loss={metrics['loss']:+.4f} "
                  f"policy_loss={metrics['policy_loss']:+.4f} "
                  f"entropy={metrics['entropy']:.4f} "
                  f"adv_alignment={advantage_alignment:+.5f} "
                  f"dlogp(+adv)={mean_delta_positive_adv:+.4f} "
                  f"dlogp(-adv)={mean_delta_negative_adv:+.4f}")
    return history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-games", type=int, default=8)
    ap.add_argument("--n-steps", type=int, default=256)
    ap.add_argument("--n-updates", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--minibatch-size", type=int, default=None,
                     help="defaults to full batch (num_games*n_steps); lower "
                          "this to fit the collected batch through a memory-"
                          "constrained GPU without changing what's collected")
    ap.add_argument("--output", default=None, help="optional JSON result path")
    args = ap.parse_args()

    cfg = RunConfig(num_vec_envs=args.num_games, num_cpus=1)
    device = torch.device(args.device)
    minibatch_size = args.minibatch_size or (args.num_games * args.n_steps)
    hp = PPOHyperparams(minibatch_size=minibatch_size)

    model, batch, n_nonzero = collect_fixed_batch(cfg, device, args.num_games, args.n_steps, args.seed)
    if n_nonzero == 0:
        print("NO nonzero-reward transitions in this batch -- re-run with more steps/games "
              "or a different seed before drawing conclusions.")
        return

    from scripts.measure_state_sensitivity import state_sensitivity, build_fixed_obs_batch
    diag_batch = build_fixed_obs_batch(cfg, n_frames=200, seed=0)
    print("\n=== state sensitivity BEFORE overfitting ===")
    before = state_sensitivity(model, diag_batch, device, "before")

    print(f"\n=== repeated optimization on the SAME fixed batch ({args.n_updates} updates) ===")
    history = run_overfit(model, batch, hp, n_updates=args.n_updates, device=device)

    print("\n=== state sensitivity AFTER overfitting ===")
    after = state_sensitivity(model, diag_batch, device, "after")

    first_loss = history[0]["loss"]
    last_loss = history[-1]["loss"]
    final_alignment = history[-1]["advantage_alignment"]

    print("\n=== verdict ===")
    print(f"policy loss: {first_loss:+.4f} -> {last_loss:+.4f} "
          f"({'FELL' if last_loss < first_loss else 'DID NOT FALL'})")
    print(f"logit state-sensitivity (mean pairwise JS): "
          f"{before['mean_pairwise_js']:.6f} -> {after['mean_pairwise_js']:.6f} "
          f"({'INCREASED' if after['mean_pairwise_js'] > before['mean_pairwise_js'] else 'DID NOT INCREASE'})")
    print(f"normalized-advantage/log-prob-change alignment: {final_alignment:+.6f} "
          f"({'POSITIVE' if final_alignment > 0 else 'NOT POSITIVE'})")

    loss_fell = last_loss < first_loss
    js_rose = after["mean_pairwise_js"] > before["mean_pairwise_js"] * 2  # meaningful, not noise
    credit_aligned = final_alignment > 0
    if loss_fell and js_rose and credit_aligned:
        print("\nPASS: PPO can convert this fixed batch's reward into state-conditioned "
              "behavior. The mechanism works in isolation -- any collapse seen in full "
              "training is NOT a basic PPO/gradient/normalization bug.")
    else:
        print("\nFAIL: at least one criterion did not hold. This points at PPO "
              "bookkeeping/gradients/normalization/model features as a real candidate "
              "cause, not just sparse exploration -- investigate before more training.")

    if args.output:
        with open(args.output, "w") as f:
            json.dump({
                "seed": args.seed, "nonzero_reward_transitions": n_nonzero,
                "before": before, "after": after,
                "first_update": history[0], "last_update": history[-1],
                "passed": bool(loss_fell and js_rose and credit_aligned),
            }, f, indent=2)
        print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
