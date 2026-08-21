"""
Builds the combat_tank_v2 PettingZoo env, applies the SuperSuit wrapper
stack per config.env_config.WRAPPER_SPEC, and vectorizes for training.

Preprocessing values (frame_skip, resize, grayscale, stack, agent_indicator,
clip_reward) are read ONLY from config/env_config.py -- never hardcoded here.
The actual pixel math (grayscale/resize) lives in envs/preprocessing.py so
training and submission/agent.py apply bit-identical transforms; here we just
wire SuperSuit's built-in wrapper equivalents (color_reduction_v0/resize_v1)
for vectorized rollout speed, and tests/test_preprocessing_equivalence.py
proves they match the hand-rolled path.

Spawn-side randomization: PettingZoo's combat_tank_v2 always names agents
first_0/second_0. Which trained policy controls which name is randomized
per-episode here so a single policy doesn't overfit to always defending one
side; the assigned side is exposed via env.unwrapped.side_map for eval/logging
(left/right spawn split).
"""
import random

import numpy as np
import supersuit as ss
from pettingzoo.atari import combat_tank_v2

from config.env_config import (
    ENV_KWARGS,
    RunConfig,
    WRAPPER_SPEC_CONFIRMED,
    assert_wrapper_spec_confirmed,
)


def make_raw_env(env_kwargs: dict = None):
    """Single unwrapped PettingZoo AEC env (used for RAM access / benchmarks / eval)."""
    kwargs = dict(ENV_KWARGS if env_kwargs is None else env_kwargs)
    return combat_tank_v2.env(**kwargs)


def make_raw_parallel_env(env_kwargs: dict = None):
    kwargs = dict(ENV_KWARGS if env_kwargs is None else env_kwargs)
    return combat_tank_v2.parallel_env(**kwargs)


def assign_sides(rng: random.Random = None) -> dict:
    """Randomize which logical policy ("policy_a"/"policy_b") controls
    first_0 vs second_0 for one episode. Returns a side_map for logging."""
    rng = rng or random
    agents = ["first_0", "second_0"]
    if rng.random() < 0.5:
        mapping = {"first_0": "policy_a", "second_0": "policy_b"}
    else:
        mapping = {"first_0": "policy_b", "second_0": "policy_a"}
    return mapping


def apply_wrapper_stack(parallel_env, wrapper_spec: dict):
    """Apply the SuperSuit wrapper stack (order matters) to a parallel env."""
    env = parallel_env
    if wrapper_spec.get("max_observation"):
        env = ss.max_observation_v0(env, 2)
    if wrapper_spec.get("frame_skip"):
        env = ss.frame_skip_v0(env, wrapper_spec["frame_skip"])
    if wrapper_spec.get("grayscale"):
        env = ss.color_reduction_v0(env, mode=wrapper_spec.get("color_reduction_mode", "full"))
    if wrapper_spec.get("resize"):
        h, w = wrapper_spec["resize"]
        env = ss.resize_v1(env, x_size=w, y_size=h)
    if wrapper_spec.get("frame_stack"):
        env = ss.frame_stack_v1(env, wrapper_spec["frame_stack"])
    if wrapper_spec.get("agent_indicator"):
        env = ss.agent_indicator_v0(env, type_only=False)
    if wrapper_spec.get("clip_reward"):
        env = ss.clip_reward_v0(env, lower_bound=-1, upper_bound=1)
    return env


def make_wrapped_parallel_env(cfg: RunConfig = None, allow_unconfirmed: bool = False):
    cfg = cfg or RunConfig()
    if not allow_unconfirmed:
        assert_wrapper_spec_confirmed()
    env = make_raw_parallel_env(cfg.env_kwargs)
    env = apply_wrapper_stack(env, cfg.wrapper_spec)
    return env


def make_vec_env(cfg: RunConfig = None, allow_unconfirmed: bool = False):
    """Build the vectorized training env: wrapped parallel env -> SuperSuit
    pettingzoo_env_to_vec_env_v1 (splits the 2-agent parallel env into a
    single-agent vec-env with 2x the sub-envs) -> concat_vec_envs_v1 for
    num_vec_envs / num_cpus parallelism, per RunConfig.
    """
    cfg = cfg or RunConfig()
    env = make_wrapped_parallel_env(cfg, allow_unconfirmed=allow_unconfirmed)
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(
        env,
        num_vec_envs=cfg.num_vec_envs,
        num_cpus=cfg.num_cpus,
        base_class="gymnasium",
    )
    return env
