"""
One-time weight surgery (not part of the regular training pipeline): resets
ONLY the conv1/conv2/conv3/trunk_fc biases in a checkpoint to a fresh draw
from PyTorch's own default bias init (uniform_(-bound, bound), bound =
1/sqrt(fan_in), computed from each layer's UNCHANGED weight tensor -- i.e.
exactly what a newly-constructed nn.Conv2d/nn.Linear of the same shape would
have gotten, not an arbitrary choice).

Why: these biases were pushed deeply negative during the pre-LeakyReLU dead
period (see the 2026-08-17 diagnosis report) and, even after ReLU->LeakyReLU,
recovery was self-limiting because the gradient available to correct a bias
is itself scaled by the (small) negative-side slope. This directly removes
that negative starting point rather than waiting for gradient descent to
climb out of it. Conv/FC WEIGHTS are left untouched (no evidence of the same
corruption pattern there), and policy_head/value_head (weights AND biases)
are left completely untouched (not implicated in the diagnosis; they carry
whatever crude preference signal PPO has already assigned them).

Also resets the Adam optimizer's internal state (exp_avg, exp_avg_sq, step)
for exactly the reset bias parameters -- leaving stale momentum/variance
estimates from the old (deeply-converged-negative) bias values would fight
against the new values under Adam's adaptive step sizing. No other
parameter's optimizer state is touched.

Step counter, train_state, and opponent_pool_meta are carried through
unchanged -- this is weight surgery on an existing run, not a fresh start.
"""
import argparse
import copy
import math

import torch
import torch.nn.init as init

from config.env_config import RunConfig
from training.ppo import PPOHyperparams, build_model

TARGET_LAYER_PATHS = ["conv.0", "conv.2", "conv.4", "trunk_fc.0"]
PROTECTED_PREFIXES = ["policy_head", "value_head"]


def get_layer(model, dotted_path):
    mod = model
    for part in dotted_path.split("."):
        mod = mod[int(part)] if part.isdigit() else getattr(mod, part)
    return mod


def fresh_bias_like(layer: torch.nn.Module, generator: torch.Generator) -> torch.Tensor:
    """Exactly PyTorch's own Conv2d/Linear.reset_parameters() bias formula,
    computed from the layer's existing (unchanged) weight shape."""
    fan_in, _ = init._calculate_fan_in_and_fan_out(layer.weight)
    bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
    new_bias = torch.empty_like(layer.bias)
    init.uniform_(new_bias, -bound, bound, generator=generator)
    return new_bias


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/latest.pt")
    ap.add_argument("--out", default=None, help="defaults to overwriting --ckpt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="print stats, write nothing")
    args = ap.parse_args()
    out_path = args.out or args.ckpt

    cfg = RunConfig()
    device = torch.device("cpu")
    model = build_model(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=PPOHyperparams().lr)

    payload = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(payload["policy_state_dict"])
    optimizer.load_state_dict(payload["optimizer_state_dict"])

    print(f"loaded checkpoint at step {payload['step']}")

    # ---- snapshot protected params for the post-hoc equality check ----
    protected_before = {
        name: p.detach().clone()
        for name, p in model.named_parameters()
        if any(name.startswith(pfx) for pfx in PROTECTED_PREFIXES)
    }
    weight_before = {
        path: get_layer(model, path).weight.detach().clone()
        for path in TARGET_LAYER_PATHS
    }

    gen = torch.Generator().manual_seed(args.seed)

    print(f"\n{'layer':12s} {'bias_mean_before':>18s} {'bias_mean_after':>18s} "
          f"{'frac_negative_before':>22s} {'frac_negative_after':>21s}")
    for path in TARGET_LAYER_PATHS:
        layer = get_layer(model, path)
        before = layer.bias.detach().clone()
        new_bias = fresh_bias_like(layer, gen)

        if not args.dry_run:
            with torch.no_grad():
                layer.bias.copy_(new_bias)
            # reset Adam state for exactly this bias param
            state = optimizer.state.get(layer.bias)
            if state:
                state["step"] = torch.zeros_like(state["step"]) if torch.is_tensor(state["step"]) else 0
                state["exp_avg"].zero_()
                state["exp_avg_sq"].zero_()

        after = layer.bias.detach() if not args.dry_run else new_bias
        print(f"{path:12s} {before.mean().item():18.5f} {after.mean().item():18.5f} "
              f"{(before <= 0).float().mean().item():22.3f} {(after <= 0).float().mean().item():21.3f}")

    # ---- verify protected params + target weights are byte-identical ----
    all_ok = True
    for name, p in model.named_parameters():
        if name in protected_before:
            if not torch.equal(p.detach(), protected_before[name]):
                print(f"UNEXPECTED CHANGE in protected param {name}!")
                all_ok = False
    for path in TARGET_LAYER_PATHS:
        w_now = get_layer(model, path).weight.detach()
        if not torch.equal(w_now, weight_before[path]):
            print(f"UNEXPECTED CHANGE in {path}.weight (should be untouched)!")
            all_ok = False
    print(f"\nprotected params (policy_head, value_head) + all target-layer WEIGHTS "
          f"unchanged: {'YES' if all_ok else 'NO -- SEE ABOVE'}")

    if args.dry_run:
        print("\n--dry-run: nothing written")
        return

    if not all_ok:
        raise RuntimeError("Refusing to save: protected/weight equality check failed")

    payload["policy_state_dict"] = model.state_dict()
    payload["optimizer_state_dict"] = optimizer.state_dict()
    # step / train_state / opponent_pool_meta intentionally left as-is
    torch.save(payload, out_path)
    print(f"\nsaved surgically-modified checkpoint to {out_path} (step unchanged: {payload['step']})")


if __name__ == "__main__":
    main()
