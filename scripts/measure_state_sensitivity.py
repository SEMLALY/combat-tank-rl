"""
Diagnostic (not part of the training pipeline): does the policy's action
distribution actually depend on the observation, or has it collapsed to a
near-constant output that happens to still read as "moderate entropy"?

Four things, on the SAME fixed 200-observation batch used elsewhere in this
project's diagnostics:
  1. Per-action logit standard deviation across the batch (low std for
     every action = the network outputs nearly the same logits regardless
     of input).
  2. Mean pairwise Jensen-Shannon divergence between action distributions
     (low JS = all 200 observations produce near-identical distributions).
  3. Fraction of observations whose action distribution materially differs
     from the batch-mean distribution (thresholded JS-to-mean).
  4. The same three measurements repeated on (a) pixel-shuffled versions of
     the same frames (destroys spatial structure, keeps per-pixel value
     statistics) and (b) constant (all-background-value) frames. If a model
     is genuinely using vision, shuffling/flattening the input should
     collapse its outputs toward MORE uniform/constant behavior than the
     real frames; if outputs barely change between real/shuffled/constant,
     the model was never using spatial structure to begin with.
"""
import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from config.env_config import RunConfig
from scripts.diagnose_checkpoint import build_fixed_obs_batch
from training.ppo import build_model, mask_invalid_logits


def js_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Jensen-Shannon divergence between two batches of categorical dists,
    elementwise over the batch dim. p, q: (N, A)."""
    m = 0.5 * (p + q)
    kl_pm = (p * ((p + eps).log() - (m + eps).log())).sum(-1)
    kl_qm = (q * ((q + eps).log() - (m + eps).log())).sum(-1)
    return 0.5 * kl_pm + 0.5 * kl_qm


@torch.no_grad()
def state_sensitivity(model, obs_batch: torch.Tensor, device, label: str):
    x = obs_batch.to(device)
    logits, _value = model.forward(x)
    logits = mask_invalid_logits(logits)
    probs = F.softmax(logits, dim=-1)  # (N, 18)

    per_action_std = logits.std(dim=0)  # (18,)

    n = probs.shape[0]
    # mean pairwise JS via a random sample of pairs (N=200 -> 19900 pairs is
    # fine to do in full, but sample for robustness to larger N later)
    idx_i, idx_j = torch.triu_indices(n, n, offset=1)
    if idx_i.numel() > 20000:
        perm = torch.randperm(idx_i.numel())[:20000]
        idx_i, idx_j = idx_i[perm], idx_j[perm]
    pairwise_js = js_divergence(probs[idx_i], probs[idx_j])

    mean_dist = probs.mean(dim=0, keepdim=True).expand_as(probs)
    js_to_mean = js_divergence(probs, mean_dist)
    # "materially differs from batch mean": threshold chosen relative to
    # ln(2) (max possible JS in nats between two point distributions) --
    # >5% of that ceiling counts as a real deviation, not float noise.
    threshold = 0.05 * np.log(2)
    frac_material = (js_to_mean > threshold).float().mean().item()

    print(f"--- {label} ---")
    print(f"  per-action logit std: mean={per_action_std.mean().item():.6f} "
          f"max={per_action_std.max().item():.6f} min={per_action_std.min().item():.6f}")
    print(f"  mean pairwise JS divergence: {pairwise_js.mean().item():.6f} "
          f"(max possible ~{np.log(2):.4f} nats)")
    print(f"  mean JS-to-batch-mean: {js_to_mean.mean().item():.6f}")
    print(f"  frac observations materially different from batch mean "
          f"(JS > {threshold:.4f}): {frac_material:.3f}")
    return {
        "per_action_logit_std_mean": per_action_std.mean().item(),
        "mean_pairwise_js": pairwise_js.mean().item(),
        "mean_js_to_batch_mean": js_to_mean.mean().item(),
        "frac_materially_different": frac_material,
    }


def make_shuffled(obs_batch: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """Per-frame spatial pixel shuffle (within each channel independently),
    destroying spatial structure while keeping the exact per-pixel value
    histogram -- if the network only cares about value statistics (e.g. a
    global brightness/background-fraction proxy) not spatial layout, this
    will barely change its output."""
    rng = np.random.RandomState(seed)
    arr = obs_batch.numpy().copy()
    n, c, h, w = arr.shape
    for i in range(n):
        for ch in range(c):
            flat = arr[i, ch].reshape(-1)
            rng.shuffle(flat)
            arr[i, ch] = flat.reshape(h, w)
    return torch.from_numpy(arr)


def make_constant(obs_batch: torch.Tensor, background_value: int = 102) -> torch.Tensor:
    """All grayscale channels pinned to the measured background value,
    indicator channels left as in the original batch (so we're not also
    testing indicator sensitivity here, just visual-content sensitivity)."""
    arr = obs_batch.numpy().copy()
    n, c, h, w = arr.shape
    n_gray = c - 2 if c > 4 else c  # heuristic matching this project's 4 gray + 2 indicator layout
    arr[:, :4] = background_value
    return torch.from_numpy(arr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="checkpoint to load; omit for a fresh model")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n-frames", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", default=None, help="optional JSON result path")
    args = ap.parse_args()

    cfg = RunConfig()
    device = torch.device(args.device)
    model = build_model(cfg).to(device)
    if args.ckpt:
        payload = torch.load(args.ckpt, map_location=device, weights_only=False)
        model.load_state_dict(payload.get("policy_state_dict", payload))
        print(f"loaded checkpoint: {args.ckpt} (step={payload.get('step', 'n/a')})")
    else:
        print("fresh (untrained) model")
    model.eval()

    real_batch = build_fixed_obs_batch(cfg, n_frames=args.n_frames, seed=args.seed)
    shuffled_batch = make_shuffled(real_batch, seed=args.seed)
    constant_batch = make_constant(real_batch)

    results = {}
    results["real"] = state_sensitivity(model, real_batch, device, "REAL frames")
    results["shuffled"] = state_sensitivity(model, shuffled_batch, device, "PIXEL-SHUFFLED frames")
    results["constant"] = state_sensitivity(model, constant_batch, device, "CONSTANT (background-only) frames")

    if args.output:
        with open(args.output, "w") as f:
            json.dump({"checkpoint": args.ckpt, "seed": args.seed,
                       "results": results}, f, indent=2)
        print(f"saved: {args.output}")

    print("\n=== interpretation ===")
    real_js = results["real"]["mean_pairwise_js"]
    shuf_js = results["shuffled"]["mean_pairwise_js"]
    const_js = results["constant"]["mean_pairwise_js"]
    if real_js < 1e-4:
        print("Real-frame pairwise JS is near-zero: the policy's output is essentially "
              "input-independent regardless of what's being measured elsewhere.")
    elif abs(real_js - shuf_js) / max(real_js, 1e-8) < 0.1:
        print("Real vs. shuffled-pixel JS are nearly identical: the network is not "
              "meaningfully using SPATIAL structure -- likely responding to coarse "
              "value statistics (e.g. how much background vs. non-background) rather "
              "than genuine visual content.")
    else:
        print("Real-frame JS meaningfully exceeds shuffled/constant JS: the network IS "
              "using spatial structure, not just aggregate pixel statistics.")


if __name__ == "__main__":
    main()
