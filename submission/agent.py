"""Self-contained tournament agent for PettingZoo Combat Tank."""

from pathlib import Path

import numpy as np
import supersuit as ss
import torch
import torch.nn as nn
from pettingzoo.atari import combat_tank_v2
from torch.distributions import Categorical


def create_environment():
    """Reproduce the observation pipeline used by the training script."""
    env = combat_tank_v2.parallel_env(
        render_mode="human",
        has_maze=True,
        is_invisible=False,
        billiard_hit=False,
    )
    env = ss.max_observation_v0(env, 2)
    env = ss.frame_skip_v0(env, 4)
    env = ss.clip_reward_v0(env, lower_bound=-1, upper_bound=1)
    env = ss.color_reduction_v0(env, mode="B")
    env = ss.resize_v1(env, x_size=84, y_size=84)
    env = ss.frame_stack_v1(env, 4)
    env = ss.agent_indicator_v0(env, type_only=False)
    return env


class _Policy(nn.Module):
    """CNN + GRU policy used by the packaged 7M-step champion."""

    MOVEMENT_ACTIONS = (0, 3, 4, 6, 7, 8, 9)
    FIRE_ACTIONS = (1, 11, 12, 14, 15, 16, 17)

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(6, 32, 8, 4), nn.LeakyReLU(0.1),
            nn.Conv2d(32, 64, 4, 2), nn.LeakyReLU(0.1),
            nn.Conv2d(64, 64, 3, 1), nn.LeakyReLU(0.1),
            nn.Flatten(),
        )
        self.trunk_fc = nn.Sequential(nn.Linear(3136, 256), nn.LeakyReLU(0.1))
        self.gru = nn.GRUCell(256, 256)
        self.movement_head = nn.Linear(256, 7)
        self.fire_head = nn.Linear(256, 2)
        self.value_head = nn.Linear(256, 1)
        self.aux_head = nn.Linear(256, 5)

    def initial_state(self, batch_size, device):
        return torch.zeros(batch_size, 256, device=device)

    def step(self, observation, recurrent_state):
        observation = observation.float()
        gray = (observation[:, :4] - 26.0) / 37.5021
        observation = torch.cat((gray, observation[:, 4:]), dim=1)
        encoded = self.trunk_fc(self.conv(observation))
        recurrent_state = self.gru(encoded, recurrent_state)
        return (
            self.movement_head(recurrent_state),
            self.fire_head(recurrent_state),
            recurrent_state,
        )

    @torch.no_grad()
    def act(self, observation, recurrent_state):
        movement_logits, fire_logits, recurrent_state = self.step(
            observation, recurrent_state
        )
        # This checkpoint was selected using stochastic evaluation. Argmax play
        # is strongly degenerate for it, so deployment intentionally samples.
        movement = Categorical(logits=movement_logits).sample()
        fire = Categorical(logits=fire_logits).sample()
        plain = torch.as_tensor(self.MOVEMENT_ACTIONS, device=movement.device)
        firing = torch.as_tensor(self.FIRE_ACTIONS, device=movement.device)
        action = torch.where(fire.bool(), firing[movement], plain[movement])
        return action, recurrent_state


class Agent(nn.Module):
    """Agent interface matching the supplied tournament template."""

    def __init__(self, env=None, checkpoint_path=None, cfg=None, device=None):
        super().__init__()
        self.env = env
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = _Policy().to(self.device)
        checkpoint = torch.load(
            checkpoint_path or Path(__file__).with_name("model.pt"),
            map_location=self.device,
            weights_only=False,
        )
        state_dict = checkpoint.get("policy_state_dict", checkpoint)
        self.model.load_state_dict(state_dict)
        self.model.eval()
        self._recurrent_state = None

    def reset(self):
        """Clear memory at an episode boundary."""
        self._recurrent_state = None

    def forward(self, state):
        return self.get_action(state)

    def act(self, state) -> int:
        """Compatibility alias used by the local evaluation tools."""
        return self.get_action(state)

    @torch.no_grad()
    def get_action(self, state=None) -> int:
        if state is None:
            self.reset()
            return -1

        observation = np.asarray(state)
        if observation.shape == (84, 84, 6):
            observation = observation.transpose(2, 0, 1)
        if observation.shape != (6, 84, 84):
            raise ValueError(
                f"Expected wrapped observation (84, 84, 6), got {observation.shape}"
            )

        # SuperSuit's initial frame stack has three empty history channels.
        # Use that signature to avoid leaking GRU state across games.
        if not np.any(observation[:3]):
            self.reset()
        if self._recurrent_state is None:
            self._recurrent_state = self.model.initial_state(1, self.device)

        tensor = torch.from_numpy(np.ascontiguousarray(observation)).unsqueeze(0)
        tensor = tensor.to(self.device)
        action, self._recurrent_state = self.model.act(tensor, self._recurrent_state)
        return int(action.item())
