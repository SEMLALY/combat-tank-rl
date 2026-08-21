"""Sequence-correct recurrent PPO for partially observable Combat Tank.

The recurrent state is carried across rollout boundaries and cleared after an
environment terminates.  PPO replay is time-major: observations are never
shuffled independently, because doing so would destroy the history the GRU is
supposed to learn from.
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.distributions import Categorical

from config.env_config import RunConfig
from training.ppo import MASKED_ACTIONS, PPOHyperparams, mask_invalid_logits


def _conv_out_size(h, w):
    for kernel, stride in ((8, 4), (4, 2), (3, 1)):
        h = (h - kernel) // stride + 1
        w = (w - kernel) // stride + 1
    return h * w * 64


class RecurrentActorCritic(nn.Module):
    """Nature CNN followed by a GRU memory and separate PPO heads."""

    # Official mode-B pipeline, measured from 2.8M pixels over 500 real
    # decisions: 82.7% background value 26, global std 37.50.
    GRAYSCALE_BACKGROUND_VALUE = 26.0
    GRAYSCALE_STD = 37.5021

    def __init__(self, in_channels, n_actions, h=84, w=84,
                 num_indicator_channels=0, hidden_size=256):
        super().__init__()
        self.num_indicator_channels = num_indicator_channels
        self.hidden_size = hidden_size
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, 8, 4), nn.LeakyReLU(0.1),
            nn.Conv2d(32, 64, 4, 2), nn.LeakyReLU(0.1),
            nn.Conv2d(64, 64, 3, 1), nn.LeakyReLU(0.1),
            nn.Flatten(),
        )
        self.trunk_fc = nn.Sequential(
            nn.Linear(_conv_out_size(h, w), 256), nn.LeakyReLU(0.1))
        self.gru = nn.GRUCell(256, hidden_size)
        self.policy_head = nn.Linear(hidden_size, n_actions)
        self.value_head = nn.Linear(hidden_size, 1)
        # Pixel-supervised representation head. It is used for pretraining;
        # PPO deployment ignores it. Outputs: own xy, opponent xy, LOS logit.
        self.aux_head = nn.Linear(hidden_size, 5)
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        nn.init.zeros_(self.policy_head.bias)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.zeros_(self.value_head.bias)
        nn.init.orthogonal_(self.aux_head.weight, gain=0.1)
        nn.init.zeros_(self.aux_head.bias)

    def initial_state(self, batch_size, device):
        return torch.zeros(batch_size, self.hidden_size, device=device)

    def normalize_input(self, x):
        x = x.float()
        n_gray = x.shape[1] - self.num_indicator_channels
        gray = ((x[:, :n_gray] - self.GRAYSCALE_BACKGROUND_VALUE)
                / self.GRAYSCALE_STD)
        if self.num_indicator_channels:
            return torch.cat((gray, x[:, n_gray:]), dim=1)
        return gray

    def encode(self, obs):
        if obs.dtype == torch.uint8:
            obs = self.normalize_input(obs)
        return self.trunk_fc(self.conv(obs))

    def step(self, obs, state):
        state = self.gru(self.encode(obs), state)
        return self.policy_head(state), self.value_head(state).squeeze(-1), state

    def sequence(self, obs, initial_state, dones):
        """Evaluate (T,N,...) observations, resetting state after dones[t]."""
        outputs, values = [], []
        state = initial_state
        for t in range(obs.shape[0]):
            logits, value, state = self.step(obs[t], state)
            outputs.append(logits)
            values.append(value)
            state = state * (~dones[t].bool()).float().unsqueeze(-1)
        return torch.stack(outputs), torch.stack(values), state

    @torch.no_grad()
    def act(self, obs, state, deterministic=False):
        logits, value, next_state = self.step(obs, state)
        dist = Categorical(logits=mask_invalid_logits(logits))
        action = dist.probs.argmax(-1) if deterministic else dist.sample()
        return action, dist.log_prob(action), value, next_state


def build_recurrent_model(cfg=None, hidden_size=256):
    cfg = cfg or RunConfig()
    c, h, w = cfg.obs_shape
    return RecurrentActorCritic(
        c, cfg.n_actions, h, w,
        2 if cfg.wrapper_spec.get("agent_indicator", False) else 0,
        hidden_size)


def recurrent_ppo_update(model, optimizer, obs, actions, old_logp, advantages,
                         returns, old_values, initial_state, dones,
                         hp: PPOHyperparams, update_policy=True):
    """PPO update over intact sequences. All tensors are time-major (T,N,...)."""
    adv_std = advantages.std()
    guarded = bool(adv_std < hp.advantage_std_floor)
    adv = (torch.zeros_like(advantages) if guarded else
           (advantages - advantages.mean()) / (adv_std + 1e-8))
    recurrent_params = (list(model.conv.parameters()) +
                        list(model.trunk_fc.parameters()) +
                        list(model.gru.parameters()))
    metrics = dict(loss=0., policy_loss=0., value_loss=0., entropy=0.,
                   approx_kl=0., n_updates=0, early_stopped_kl=False,
                   advantage_guard_triggered=guarded,
                   update_policy=update_policy)
    for _ in range(hp.n_epochs):
        if update_policy:
            logits, values, _ = model.sequence(obs, initial_state, dones)
        else:
            # A reward-free rollout can fit only the final critic head. This
            # preserves the CNN, GRU and actor exactly, including optimizer
            # momentum (parameters with grad=None are skipped by Adam).
            with torch.no_grad():
                features = []
                state = initial_state
                for t in range(obs.shape[0]):
                    state = model.gru(model.encode(obs[t]), state)
                    features.append(state)
                    state = state * (~dones[t].bool()).float().unsqueeze(-1)
                features = torch.stack(features)
                logits = model.policy_head(features)
            values = model.value_head(features).squeeze(-1)
        dist = Categorical(logits=mask_invalid_logits(logits))
        logp = dist.log_prob(actions)
        ratio = (logp - old_logp).exp()
        pg = torch.maximum(-adv * ratio,
                           -adv * ratio.clamp(1-hp.clip_coef, 1+hp.clip_coef)).mean()
        if not update_policy:
            pg = torch.zeros((), device=obs.device)
        clipped_v = old_values + (values-old_values).clamp(-hp.clip_coef, hp.clip_coef)
        vf = .5 * torch.maximum((values-returns).square(),
                                (clipped_v-returns).square()).mean()
        entropy = dist.entropy().mean()
        loss = pg + hp.vf_coef * vf - (hp.ent_coef * entropy if update_policy else 0.)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if update_policy:
            nn.utils.clip_grad_norm_(recurrent_params, hp.max_grad_norm)
            nn.utils.clip_grad_norm_(model.policy_head.parameters(), hp.max_grad_norm)
        nn.utils.clip_grad_norm_(model.value_head.parameters(), hp.max_grad_norm)
        optimizer.step()
        with torch.no_grad():
            logratio = logp-old_logp
            kl = ((logratio.exp()-1)-logratio).mean().item()
        metrics['loss'] += loss.item(); metrics['policy_loss'] += pg.item()
        metrics['value_loss'] += vf.item(); metrics['entropy'] += entropy.item()
        metrics['approx_kl'] += kl; metrics['n_updates'] += 1
        if update_policy and hp.target_kl is not None and kl > hp.target_kl:
            metrics['early_stopped_kl'] = True
            break
    n=max(metrics['n_updates'],1)
    for key in ('loss','policy_loss','value_loss','entropy','approx_kl'):
        metrics[key] /= n
    return metrics
