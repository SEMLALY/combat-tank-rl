"""Auditable rollout collection against a stationary random opponent.

This deliberately uses independent raw parallel PettingZoo environments
instead of SuperSuit's flattened vector adapter. Each game's live side is
explicit, temporal preprocessing reproduces the configured max/skip stack,
and only live-side transitions are returned to PPO.
"""
from dataclasses import dataclass
import copy
import hashlib
import random

import numpy as np
import torch

from config.env_config import RunConfig
from envs.factory import make_raw_parallel_env
from envs.preprocessing import TemporalFrameStacker, append_agent_indicator
from training.shaping import (CombatRewardShaper, combat_state_target,
                              direct_los_potential, potential_shaping)


@dataclass
class FixedOpponentStep:
    observations: np.ndarray
    environment_rewards: np.ndarray
    shaping_rewards: np.ndarray
    rewards: np.ndarray
    dones: np.ndarray
    live_sides: tuple[str, ...]
    shaping_components: dict[str, np.ndarray] | None = None


class FixedRandomOpponentCollector:
    """A small correctness-first vector collector (one Python env per game)."""

    def __init__(self, cfg: RunConfig, num_games: int, seed: int = 0,
                 randomize_live_side: bool = True, opponent_action_fn=None):
        self.cfg = cfg
        self.num_games = num_games
        self.frame_skip = int(cfg.wrapper_spec.get("frame_skip", 1))
        self.max_frames = 2 if cfg.wrapper_spec.get("max_observation") else 1
        self.randomize_live_side = randomize_live_side
        self.opponent_action_fn = opponent_action_fn
        self.shaping_scale = 0.0
        self.shaping_gamma = 0.99
        self.potentials = [0.0] * num_games
        self.dense_shapers = None
        self.rngs = [random.Random(seed + i) for i in range(num_games)]
        self.envs = [make_raw_parallel_env(cfg.env_kwargs) for _ in range(num_games)]
        self.stackers = [self._new_stacker() for _ in range(num_games)]
        self.live_sides = ["first_0"] * num_games
        self.raw_observations = [None] * num_games

    def _new_stacker(self):
        return TemporalFrameStacker(
            num_stack=int(self.cfg.wrapper_spec.get("frame_stack", 1)),
            size=tuple(self.cfg.wrapper_spec.get("resize", self.cfg.obs_shape[1:])),
            max_observation_frames=self.max_frames,
        )

    def _choose_side(self, i: int) -> str:
        if not self.randomize_live_side:
            return "first_0"
        return "first_0" if self.rngs[i].random() < 0.5 else "second_0"

    def _with_indicator(self, stacked, side):
        if self.cfg.wrapper_spec.get("agent_indicator", False):
            return append_agent_indicator(stacked, 0 if side == "first_0" else 1)
        return stacked

    def _reset_game(self, i: int, seed=None):
        raw, _ = self.envs[i].reset(seed=seed)
        side = self._choose_side(i)
        self.live_sides[i] = side
        self.raw_observations[i] = raw
        if (self.opponent_action_fn is not None and
                hasattr(self.opponent_action_fn,"reset_game")):
            other="second_0" if side=="first_0" else "first_0"
            self.opponent_action_fn.reset_game(i,other,raw[other])
        self.potentials[i] = (direct_los_potential(raw[side])
                              if self.shaping_scale != 0.0 else 0.0)
        if self.dense_shapers is not None:
            self.dense_shapers[i].reset(raw[side], side)
        self.stackers[i] = self._new_stacker()
        stacked = self.stackers[i].reset(raw[side])
        return self._with_indicator(stacked, side)

    def reset(self, seed: int = None) -> np.ndarray:
        observations = [self._reset_game(i, None if seed is None else seed + i)
                        for i in range(self.num_games)]
        return np.stack(observations)

    def configure_shaping(self, scale: float = 0.0, gamma: float = 0.99):
        self.shaping_scale = float(scale)
        self.shaping_gamma = float(gamma)
        return self

    def configure_dense_shaping(self, scale: float = 1.0):
        self.dense_shapers = [CombatRewardShaper(scale) for _ in range(self.num_games)]
        return self

    def set_dense_shaping_scale(self, scale: float):
        if self.dense_shapers is not None:
            for shaper in self.dense_shapers:
                shaper.set_scale(scale)

    def state_targets(self):
        """Pixel-derived dense labels aligned with the current observations."""
        targets, valid = [], []
        for raw, side in zip(self.raw_observations, self.live_sides):
            target, is_valid = combat_state_target(raw[side], side)
            targets.append(target); valid.append(is_valid)
        return np.stack(targets), np.asarray(valid, dtype=np.float32)

    def step(self, live_actions) -> FixedOpponentStep:
        live_actions = np.asarray(live_actions)
        if live_actions.shape != (self.num_games,):
            raise ValueError(f"expected {self.num_games} live actions, got {live_actions.shape}")

        next_obs, environment_rewards, shaping_rewards, rewards, dones, sides = [], [], [], [], [], []
        component_rows = []
        for i, (env, live_action) in enumerate(zip(self.envs, live_actions)):
            side = self.live_sides[i]
            other = "second_0" if side == "first_0" else "first_0"
            total_reward = 0.0
            done = False
            latest_raw = self.raw_observations[i]
            opponent_action = (
                int(self.opponent_action_fn(i, other, latest_raw[other]))
                if self.opponent_action_fn is not None
                else self.rngs[i].randrange(self.cfg.n_actions)
            )

            for _ in range(self.frame_skip):
                joint_action = {
                    side: int(live_action),
                    other: opponent_action,
                }
                raw, reward, terminated, truncated, _info = env.step(joint_action)
                total_reward += float(reward.get(side, 0.0))
                if side in raw:
                    self.stackers[i].observe_raw(raw[side])
                latest_raw = raw
                done = bool(terminated.get(side, False) or truncated.get(side, False))
                if done:
                    break

            environment_reward = (np.clip(total_reward, -1, 1) if
                                  self.cfg.wrapper_spec.get("clip_reward") else total_reward)
            if self.shaping_scale != 0.0:
                next_potential = 0.0 if done else direct_los_potential(latest_raw[side])
                shaping_reward = self.shaping_scale * potential_shaping(
                    self.potentials[i], next_potential, self.shaping_gamma)
            else:
                next_potential = 0.0
                shaping_reward = 0.0
            if self.dense_shapers is not None:
                shaping_frame = latest_raw.get(side, self.raw_observations[i][side])
                components = self.dense_shapers[i].step(
                    shaping_frame, side, int(live_action), environment_reward, done)
                shaping_reward += sum(components.values())
            else:
                components = {}
            environment_rewards.append(environment_reward)
            shaping_rewards.append(shaping_reward)
            rewards.append(environment_reward + shaping_reward)
            dones.append(done)
            sides.append(side)
            component_rows.append(components)

            if done:
                next_obs.append(self._reset_game(i))
            else:
                self.potentials[i] = next_potential
                self.raw_observations[i] = latest_raw
                stacked = self.stackers[i].finish_decision()
                next_obs.append(self._with_indicator(stacked, side))

        component_names = sorted({name for row in component_rows for name in row})
        component_arrays = {name: np.asarray([row.get(name, 0.0) for row in component_rows],
                                             dtype=np.float32)
                            for name in component_names}
        return FixedOpponentStep(
            observations=np.stack(next_obs),
            environment_rewards=np.asarray(environment_rewards, dtype=np.float32),
            shaping_rewards=np.asarray(shaping_rewards, dtype=np.float32),
            rewards=np.asarray(rewards, dtype=np.float32),
            dones=np.asarray(dones, dtype=np.float32),
            live_sides=tuple(sides),
            shaping_components=component_arrays,
        )

    def close(self):
        for env in self.envs:
            env.close()


def frozen_model_copy(model: torch.nn.Module, device=None) -> torch.nn.Module:
    """Return a storage-independent, inference-only snapshot of ``model``."""
    frozen = copy.deepcopy(model)
    if device is not None:
        frozen = frozen.to(device)
    frozen.eval()
    for parameter in frozen.parameters():
        parameter.requires_grad_(False)
    return frozen


def model_checksum(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()
