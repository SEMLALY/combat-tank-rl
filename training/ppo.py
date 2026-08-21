"""
Nature-CNN actor-critic + hand-rolled clipped-surrogate PPO.

Why hand-rolled instead of wrapping SB3's PPO: this project needs a custom
self-play loop -- per-episode opponent sampling from a growing OpponentPool,
frozen opponent inference interleaved with trainable-policy rollout
collection on a per-sub-env basis, and mid-rollout side/lineage bookkeeping.
SB3's PPO owns its own rollout loop end-to-end and fighting that abstraction
to inject "half the vec-envs run a frozen snapshot this episode" would need
more glue/monkey-patching than just writing the ~150-line update rule
directly against our own buffer. The actor-critic module and GAE/clip math
below are standard PPO (Schulman et al.) with nothing exotic.
"""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from config.env_config import RunConfig


# UP and DOWN match NOOP in the verified probe. The diagonal controls are NOT
# aliases despite sharing short-horizon RAM byte footprints: a 50K canonical-
# only gate produced 100% scoreless stochastic trajectories, while the full
# diagonal action set scores reliably. Keep those essential movement controls.
MASKED_ACTIONS = (2, 5)


def mask_invalid_logits(logits: torch.Tensor) -> torch.Tensor:
    masked = logits.clone()
    masked[..., list(MASKED_ACTIONS)] = torch.finfo(masked.dtype).min
    return masked


def _conv_out_size(h, w):
    def conv2d_size(size, kernel, stride):
        return (size - kernel) // stride + 1
    h = conv2d_size(conv2d_size(conv2d_size(h, 8, 4), 4, 2), 3, 1)
    w = conv2d_size(conv2d_size(conv2d_size(w, 8, 4), 4, 2), 3, 1)
    return h * w * 64


class NatureCNNActorCritic(nn.Module):
    """Shared conv trunk (Mnih et al. 2015 Nature-CNN), separate policy/value heads."""

    # Measured 2026-08-17 from 800 real frames sampled across an episode
    # (grayscale-stacked channels only): 83.3% of pixels are exactly this
    # background value. See the conv1 dead-filter investigation below.
    GRAYSCALE_BACKGROUND_VALUE = 26.0
    GRAYSCALE_STD = 37.5021

    def __init__(self, in_channels: int, n_actions: int, h: int = 84, w: int = 84,
                 num_indicator_channels: int = 0):
        super().__init__()
        self.num_indicator_channels = num_indicator_channels
        # LeakyReLU (not ReLU): the plain-ReLU version of this trunk died
        # outright during training -- by ~30M steps every unit past conv1 was
        # permanently zeroed (verified: 92%/91%/100% dead fraction layer by
        # layer), making the policy head see a constant zero feature vector
        # regardless of the observation. A fully-dead ReLU unit has exactly
        # zero gradient, so it can never recover once it happens; LeakyReLU's
        # negative-side slope keeps gradient flowing through units that would
        # otherwise die, so a bad update can't permanently kill them.
        # No learnable params added, so old checkpoints still load cleanly.
        #
        # Slope raised 0.01 -> 0.1 (2026-08-17): the 0.01 slope stopped units
        # from being PERMANENTLY dead, but conv biases pushed deeply negative
        # during the earlier dead period were still stuck -- the gradient
        # available to correct a bias back toward positive is itself scaled
        # by the same slope, so a 0.01 slope makes recovery from a deep
        # negative bias self-limiting (~100x weaker correction signal than a
        # healthy unit gets), confirmed empirically: unique_argmax_actions
        # stayed at 1 across 5.3M+ steps of resumed training under 0.01. 0.1
        # is a standard, well-precedented LeakyReLU value; this alone does
        # NOT fix the existing corrupted biases (see scripts/reset_dead_biases.py
        # for that -- a one-time surgical reset), it only makes ongoing
        # gradient flow ~10x stronger so the same trap doesn't re-form as easily.
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4), nn.LeakyReLU(0.1),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.LeakyReLU(0.1),
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.LeakyReLU(0.1),
            nn.Flatten(),
        )
        flat = _conv_out_size(h, w)
        self.trunk_fc = nn.Sequential(nn.Linear(flat, 512), nn.LeakyReLU(0.1))
        self.policy_head = nn.Linear(512, n_actions)
        self.value_head = nn.Linear(512, 1)

        # Small orthogonal init on the heads (2026-08-17, v3 restart): PyTorch's
        # default Linear init let policy_head produce absmax-836 logits during
        # the bias-reset surgery once trunk_fc's output scale jumped (previously
        # tiny/attenuated -> suddenly normal-scale once the dead-period bias
        # residue was cleared), which single-handedly dominated the model-wide
        # grad-norm clip and starved conv1's gradient during exactly the updates
        # that should have corrected it. Standard PPO practice (orthogonal init,
        # small gain on the policy output, unit gain on the value output) keeps
        # initial logits small/well-behaved regardless of what scale the trunk's
        # output ends up at, so a single layer can't blow out the shared clip.
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        nn.init.zeros_(self.policy_head.bias)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.zeros_(self.value_head.bias)

    def normalize_input(self, x: torch.Tensor) -> torch.Tensor:
        """The ONE place pixel->model-input scaling happens. Called from
        forward() and reused verbatim by scripts/diagnose_checkpoint.py
        (which replicates the forward pass layer-by-layer to read
        pre-activations) so there is no second copy of this logic to drift
        out of sync -- exactly the training/inference equivalence risk
        flagged when this was introduced.

        Input normalization (2026-08-17, v4 restart): grayscale-stacked
        channels center+scale on the measured real-pixel background
        statistics (GRAYSCALE_BACKGROUND_VALUE/STD above) instead of a plain
        /255. With the old /255 scaling, ~83% of every frame sat at a single
        large POSITIVE constant (102/255 ~= 0.4) rather than ~0 -- since conv
        weights are ~zero-mean/symmetric-random at init, that constant offset
        alone (not actual visual content) determined a filter's
        pre-activation sign almost everywhere, producing a confirmed bimodal
        dead/alive split at conv1 (~1/3 of filters >95% dead, ~1/3 <5% dead,
        consistent across 6 different init seeds -- structural, not
        seed-luck) that never recovered across two prior fix attempts
        targeting other mechanisms. Centering the background near 0 means a
        filter's response to background-only receptive fields is dominated
        by its (small, freely-learnable) bias rather than a weight-sign
        lottery against a large constant.

        Indicator channels: BUG, fixed 2026-08-18. Previously divided by 255
        like the grayscale channels, turning the "active" side-indicator (a
        clean uint8 1) into 0.0039 -- already tiny against the old /255
        grayscale scale, and became relatively even smaller once grayscale
        was rescaled to roughly [-3, 3] here (ratio of indicator-signal to
        grayscale-signal magnitude dropped ~5x further). Since
        FixedRandomOpponentCollector (and self-play generally) randomizes
        which side is "live" per episode, an all-but-erased indicator means
        the network has almost no usable signal for which side it's
        playing -- a plausible contributor to the observation-insensitive
        collapse pattern (rising top-action-probability, falling entropy,
        flat held-out win rate) seen across all three fixed-opponent seeds.
        Indicator channels are already clean 0/1 in their raw uint8 form;
        passed through as-is, no rescaling needed.
        """
        x = x.float()
        n_ind = self.num_indicator_channels
        n_gray = x.shape[1] - n_ind
        gray = (x[:, :n_gray] - self.GRAYSCALE_BACKGROUND_VALUE) / self.GRAYSCALE_STD
        if n_ind > 0:
            ind = x[:, n_gray:]
            return torch.cat([gray, ind], dim=1)
        return gray

    def forward(self, obs_uint8_or_float):
        x = obs_uint8_or_float
        if x.dtype == torch.uint8:
            x = self.normalize_input(x)
        feats = self.trunk_fc(self.conv(x))
        logits = self.policy_head(feats)
        value = self.value_head(feats).squeeze(-1)
        return logits, value

    @torch.no_grad()
    def act(self, obs, deterministic: bool = False):
        logits, value = self.forward(obs)
        logits = mask_invalid_logits(logits)
        dist = Categorical(logits=logits)
        action = dist.probs.argmax(dim=-1) if deterministic else dist.sample()
        logp = dist.log_prob(action)
        return action, logp, value

    def evaluate_actions(self, obs, actions):
        logits, value = self.forward(obs)
        logits = mask_invalid_logits(logits)
        dist = Categorical(logits=logits)
        logp = dist.log_prob(actions)
        entropy = dist.entropy()
        return logp, entropy, value


def build_model(cfg: RunConfig = None, obs_shape=None, n_actions=None) -> NatureCNNActorCritic:
    cfg = cfg or RunConfig()
    c, h, w = obs_shape or cfg.obs_shape
    n = n_actions or cfg.n_actions
    num_indicator = 2 if cfg.wrapper_spec.get("agent_indicator", False) else 0
    return NatureCNNActorCritic(in_channels=c, n_actions=n, h=h, w=w,
                                 num_indicator_channels=num_indicator)


@dataclass
class PPOHyperparams:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    lr: float = 2.5e-4
    n_epochs: int = 4
    minibatch_size: int = 256
    advantage_std_floor: float = 1e-3
    target_kl: float = 0.015


def compute_gae(rewards, values, dones, last_value, gamma, gae_lambda):
    """rewards/values/dones: (T, N) numpy or torch. last_value: (N,).
    Returns (advantages, returns), same shape as rewards."""
    T, N = rewards.shape
    advantages = torch.zeros_like(rewards)
    lastgaelam = torch.zeros(N, device=rewards.device)
    for t in reversed(range(T)):
        nextvalues = last_value if t == T - 1 else values[t + 1]
        nextnonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * nextvalues * nextnonterminal - values[t]
        lastgaelam = delta + gamma * gae_lambda * nextnonterminal * lastgaelam
        advantages[t] = lastgaelam
    returns = advantages + values
    return advantages, returns


def ppo_update(model: NatureCNNActorCritic, optimizer: torch.optim.Optimizer,
                obs, actions, old_logp, advantages, returns, old_values,
                hp: PPOHyperparams, update_policy: bool = True,
                update_trunk: bool = True):
    """obs: (B, C, H, W); actions/old_logp/advantages/returns/old_values: (B,).
    Returns a dict of scalar metrics (loss, clip_fraction, approx_kl, entropy)."""
    B = obs.shape[0]
    advantage_std = advantages.std()
    if advantage_std < hp.advantage_std_floor:
        adv_norm = torch.zeros_like(advantages)
        advantage_guard_triggered = True
    else:
        adv_norm = (advantages - advantages.mean()) / (advantage_std + 1e-8)
        advantage_guard_triggered = False

    idx = torch.randperm(B, device=obs.device)
    metrics = {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0,
               "entropy": 0.0, "clip_fraction": 0.0, "approx_kl": 0.0,
               "trunk_grad_norm": 0.0, "policy_grad_norm": 0.0,
               "value_grad_norm": 0.0, "n_updates": 0}
    metrics.update({"early_stopped_kl": False,
                    "advantage_guard_triggered": advantage_guard_triggered,
                    "update_policy": update_policy, "update_trunk": update_trunk})

    # Per-group grad clipping (v3 restart, 2026-08-17): a single global
    # clip_grad_norm_(model.parameters(), ...) lets one head's gradient spike
    # dominate the shared norm and proportionally shrink every other
    # parameter's gradient, including conv1's -- confirmed as the mechanism
    # behind the post-bias-reset oscillation (policy_head logits hit absmax
    # 836, conv1's would-be-dead fraction never moved across the whole
    # 14.85M-step window). Clipping the trunk and each head independently
    # means a policy_head spike can no longer starve the conv trunk's update.
    trunk_params = list(model.conv.parameters()) + list(model.trunk_fc.parameters())
    policy_head_params = list(model.policy_head.parameters())
    value_head_params = list(model.value_head.parameters())

    stop_for_kl = False
    for _ in range(hp.n_epochs):
        for start in range(0, B, hp.minibatch_size):
            mb = idx[start:start + hp.minibatch_size]
            if update_trunk:
                logp, entropy, value = model.evaluate_actions(obs[mb], actions[mb])
            else:
                # A zero-signal batch may train the critic's final head, but
                # must not alter the visual features shared with the actor.
                with torch.no_grad():
                    x = obs[mb]
                    if x.dtype == torch.uint8:
                        x = model.normalize_input(x)
                    features = model.trunk_fc(model.conv(x))
                    actor_logits = mask_invalid_logits(model.policy_head(features))
                    frozen_dist = Categorical(logits=actor_logits)
                    logp = frozen_dist.log_prob(actions[mb])
                    entropy = frozen_dist.entropy()
                value = model.value_head(features).squeeze(-1)
            logratio = logp - old_logp[mb]
            ratio = logratio.exp()

            mb_adv = adv_norm[mb]
            pg_loss1 = -mb_adv * ratio
            pg_loss2 = -mb_adv * torch.clamp(ratio, 1 - hp.clip_coef, 1 + hp.clip_coef)
            policy_loss = (torch.max(pg_loss1, pg_loss2).mean()
                           if update_policy else torch.zeros((), device=obs.device))

            v_clipped = old_values[mb] + torch.clamp(
                value - old_values[mb], -hp.clip_coef, hp.clip_coef)
            v_loss_unclipped = (value - returns[mb]) ** 2
            v_loss_clipped = (v_clipped - returns[mb]) ** 2
            value_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

            entropy_loss = entropy.mean()
            entropy_term = hp.ent_coef * entropy_loss if update_policy else 0.0
            loss = policy_loss - entropy_term + hp.vf_coef * value_loss

            optimizer.zero_grad()
            loss.backward()
            trunk_grad_norm = (nn.utils.clip_grad_norm_(trunk_params, hp.max_grad_norm)
                               if update_trunk else torch.tensor(0.0))
            policy_grad_norm = (nn.utils.clip_grad_norm_(policy_head_params, hp.max_grad_norm)
                                if update_policy else torch.tensor(0.0))
            value_grad_norm = nn.utils.clip_grad_norm_(value_head_params, hp.max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                clip_fraction = ((ratio - 1.0).abs() > hp.clip_coef).float().mean().item()
                approx_kl = ((ratio - 1) - logratio).mean().item()

            metrics["loss"] += loss.item()
            metrics["policy_loss"] += policy_loss.item()
            metrics["value_loss"] += value_loss.item()
            metrics["entropy"] += entropy_loss.item()
            metrics["clip_fraction"] += clip_fraction
            metrics["approx_kl"] += approx_kl
            metrics["trunk_grad_norm"] += float(trunk_grad_norm)
            metrics["policy_grad_norm"] += float(policy_grad_norm)
            metrics["value_grad_norm"] += float(value_grad_norm)
            metrics["n_updates"] += 1

            if update_policy and hp.target_kl is not None and approx_kl > hp.target_kl:
                metrics["early_stopped_kl"] = True
                stop_for_kl = True
                break
        if stop_for_kl:
            break

    n = max(metrics["n_updates"], 1)
    for k in list(metrics.keys()):
        if k not in ("n_updates", "early_stopped_kl", "advantage_guard_triggered",
                     "update_policy", "update_trunk"):
            metrics[k] /= n
    return metrics
