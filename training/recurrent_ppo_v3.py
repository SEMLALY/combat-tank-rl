"""Factorized recurrent PPO used by the V3 Combat Tank curriculum."""
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.distributions import Categorical

from config.env_config import RunConfig
from training.ppo import PPOHyperparams
from training.recurrent_ppo import RecurrentActorCritic, _conv_out_size


# Seven genuinely distinct movement controls. UP/DOWN are omitted because the
# verified action probe found them equivalent to NOOP. Each movement can be
# combined independently with FIRE, producing the corresponding ALE action.
MOVEMENT_ACTIONS = torch.tensor((0, 3, 4, 6, 7, 8, 9), dtype=torch.long)
FIRE_ACTIONS = torch.tensor((1, 11, 12, 14, 15, 16, 17), dtype=torch.long)


def compose_actions(movement: torch.Tensor, fire: torch.Tensor) -> torch.Tensor:
    normal = MOVEMENT_ACTIONS.to(movement.device)[movement]
    firing = FIRE_ACTIONS.to(movement.device)[movement]
    return torch.where(fire.bool(), firing, normal)


def split_actions(actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    movement = torch.empty_like(actions)
    fire = torch.empty_like(actions)
    found = torch.zeros_like(actions, dtype=torch.bool)
    for i, (plain, firing) in enumerate(zip(MOVEMENT_ACTIONS, FIRE_ACTIONS)):
        plain_mask = actions == plain.to(actions.device)
        fire_mask = actions == firing.to(actions.device)
        movement[plain_mask | fire_mask] = i
        fire[plain_mask] = 0
        fire[fire_mask] = 1
        found |= plain_mask | fire_mask
    if not bool(found.all()):
        invalid = actions[~found].detach().cpu().unique().tolist()
        raise ValueError(f"actions cannot be represented by V3 heads: {invalid}")
    return movement, fire


class FactorizedRecurrentActorCritic(RecurrentActorCritic):
    """CNN+GRU with independent movement and fire decisions."""

    def __init__(self, in_channels, h=84, w=84, num_indicator_channels=0,
                 hidden_size=256):
        nn.Module.__init__(self)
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
        self.movement_head = nn.Linear(hidden_size, len(MOVEMENT_ACTIONS))
        self.fire_head = nn.Linear(hidden_size, 2)
        self.value_head = nn.Linear(hidden_size, 1)
        self.aux_head = nn.Linear(hidden_size, 5)
        for head in (self.movement_head, self.fire_head):
            nn.init.orthogonal_(head.weight, gain=0.01)
            nn.init.zeros_(head.bias)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.zeros_(self.value_head.bias)
        nn.init.orthogonal_(self.aux_head.weight, gain=0.1)
        nn.init.zeros_(self.aux_head.bias)

    def step(self, obs, state):
        state = self.gru(self.encode(obs), state)
        return (self.movement_head(state), self.fire_head(state),
                self.value_head(state).squeeze(-1), state)

    def sequence(self, obs, initial_state, dones):
        movements, fires, values = [], [], []
        state = initial_state
        for t in range(obs.shape[0]):
            movement, fire, value, state = self.step(obs[t], state)
            movements.append(movement); fires.append(fire); values.append(value)
            state = state * (~dones[t].bool()).float().unsqueeze(-1)
        return (torch.stack(movements), torch.stack(fires),
                torch.stack(values), state)

    @torch.no_grad()
    def act(self, obs, state, deterministic=False):
        movement_logits, fire_logits, value, next_state = self.step(obs, state)
        movement_dist = Categorical(logits=movement_logits)
        fire_dist = Categorical(logits=fire_logits)
        if deterministic:
            movement = movement_dist.probs.argmax(-1)
            fire = fire_dist.probs.argmax(-1)
        else:
            movement = movement_dist.sample()
            fire = fire_dist.sample()
        action = compose_actions(movement, fire)
        logp = movement_dist.log_prob(movement) + fire_dist.log_prob(fire)
        return action, logp, value, next_state


def build_v3_model(cfg=None, hidden_size=256):
    cfg = cfg or RunConfig()
    c, h, w = cfg.obs_shape
    return FactorizedRecurrentActorCritic(
        c, h, w, 2 if cfg.wrapper_spec.get("agent_indicator", False) else 0,
        hidden_size)


def transfer_v2_representation(model, checkpoint):
    """Load compatible perception, memory and critic weights from V2."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    source = payload.get("policy_state_dict", payload)
    allowed = ("conv.", "trunk_fc.", "gru.", "value_head.", "aux_head.")
    compatible = {k: v for k, v in source.items()
                  if k.startswith(allowed) and k in model.state_dict()
                  and model.state_dict()[k].shape == v.shape}
    missing, unexpected = model.load_state_dict(compatible, strict=False)
    return {"loaded": sorted(compatible), "missing": missing,
            "unexpected": unexpected}


def factorized_ppo_update(model, optimizer, obs, actions, old_logp, advantages,
                          returns, old_values, initial_states, dones,
                          hp: PPOHyperparams, replay_steps=128,
                          update_policy=True):
    """PPO over long GAE windows, replayed as memory-safe recurrent chunks.

    ``initial_states[t]`` is the state that produced ``obs[t]`` during
    collection. Chunks remain time-major and never shuffle individual frames.
    """
    adv_std = advantages.std()
    guarded = bool(adv_std < hp.advantage_std_floor)
    adv = (torch.zeros_like(advantages) if guarded else
           (advantages - advantages.mean()) / (adv_std + 1e-8))
    trunk = (list(model.conv.parameters()) + list(model.trunk_fc.parameters()) +
             list(model.gru.parameters()))
    actor = list(model.movement_head.parameters()) + list(model.fire_head.parameters())
    metrics = dict(loss=0., policy_loss=0., value_loss=0., entropy=0.,
                   approx_kl=0., n_updates=0, early_stopped_kl=False,
                   advantage_guard_triggered=guarded,
                   update_policy=update_policy)
    T = obs.shape[0]
    stop = False
    for _ in range(hp.n_epochs):
        # Preserve temporal order. Offset alternates so chunk boundaries do not
        # permanently align with the same game events.
        for start in range(0, T, replay_steps):
            end = min(start + replay_steps, T)
            if update_policy:
                movement_logits, fire_logits, values, _ = model.sequence(
                    obs[start:end], initial_states[start].detach(), dones[start:end])
            else:
                # Reward-free windows must not teach the actor from arbitrary
                # critic bootstrap noise. Fit only value_head, preserving the
                # representation, memory and both actor heads exactly.
                with torch.no_grad():
                    features=[];state=initial_states[start].detach()
                    for t in range(start,end):
                        state=model.gru(model.encode(obs[t]),state)
                        features.append(state)
                        state=state*(~dones[t].bool()).float().unsqueeze(-1)
                    features=torch.stack(features)
                    movement_logits=model.movement_head(features)
                    fire_logits=model.fire_head(features)
                values=model.value_head(features).squeeze(-1)
            movement, fire = split_actions(actions[start:end])
            md = Categorical(logits=movement_logits)
            fd = Categorical(logits=fire_logits)
            logp = md.log_prob(movement) + fd.log_prob(fire)
            ratio = (logp - old_logp[start:end]).exp()
            a = adv[start:end]
            pg = torch.maximum(-a * ratio,
                               -a * ratio.clamp(1-hp.clip_coef, 1+hp.clip_coef)).mean()
            if not update_policy:
                pg=torch.zeros((),device=obs.device)
            old_v = old_values[start:end]
            target = returns[start:end]
            clipped_v = old_v + (values-old_v).clamp(-hp.clip_coef,hp.clip_coef)
            vf = .5*torch.maximum((values-target).square(),
                                  (clipped_v-target).square()).mean()
            entropy = (md.entropy()+fd.entropy()).mean()
            loss = pg + hp.vf_coef*vf - (hp.ent_coef*entropy if update_policy else 0.)
            optimizer.zero_grad(set_to_none=True); loss.backward()
            if update_policy:
                nn.utils.clip_grad_norm_(trunk, hp.max_grad_norm)
                nn.utils.clip_grad_norm_(actor, hp.max_grad_norm)
            nn.utils.clip_grad_norm_(model.value_head.parameters(), hp.max_grad_norm)
            optimizer.step()
            with torch.no_grad():
                lr = logp-old_logp[start:end]
                kl = ((lr.exp()-1)-lr).mean().item()
            metrics['loss'] += loss.item(); metrics['policy_loss'] += pg.item()
            metrics['value_loss'] += vf.item(); metrics['entropy'] += entropy.item()
            metrics['approx_kl'] += kl; metrics['n_updates'] += 1
            if update_policy and hp.target_kl is not None and kl > hp.target_kl:
                metrics['early_stopped_kl'] = True; stop = True; break
        if stop: break
    n=max(metrics['n_updates'],1)
    for key in ('loss','policy_loss','value_loss','entropy','approx_kl'):
        metrics[key] /= n
    return metrics
