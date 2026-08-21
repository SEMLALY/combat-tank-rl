"""
Asserts training-time preprocessing (envs/factory.py's SuperSuit wrapper
stack) and inference-time preprocessing (envs/preprocessing.py, as used by
submission/agent.py) produce bit-exact-equivalent output on the same input
frames -- deterministic synthetic frames (fixed seed) plus a short real-env
run.
"""
import numpy as np
import pytest

from config.env_config import RunConfig
from envs.preprocessing import (
    FrameStacker,
    append_agent_indicator,
    preprocess_single_frame,
)


def make_synthetic_frame(seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    return rng.randint(0, 256, size=(256, 160, 3), dtype=np.uint8)


def test_blue_channel_resize_matches_supersuit_on_synthetic_frames():
    import supersuit as ss
    from pettingzoo.utils.env import ParallelEnv
    import gymnasium as gym

    class _OneFrameEnv(ParallelEnv):
        """Minimal 2-agent parallel env that always returns a fixed synthetic
        frame, so we can push it through the exact SuperSuit color_reduction_v0
        + resize_v1 wrappers and compare against envs/preprocessing.py."""
        metadata = {"name": "_one_frame_env"}

        def __init__(self, frame):
            self.possible_agents = ["first_0", "second_0"]
            self.agents = list(self.possible_agents)
            self._frame = frame

        def observation_space(self, agent):
            return gym.spaces.Box(0, 255, (256, 160, 3), dtype=np.uint8)

        def action_space(self, agent):
            return gym.spaces.Discrete(18)

        def reset(self, seed=None, options=None):
            self.agents = list(self.possible_agents)
            return {a: self._frame for a in self.agents}, {a: {} for a in self.agents}

        def step(self, actions):
            obs = {a: self._frame for a in self.agents}
            rew = {a: 0.0 for a in self.agents}
            term = {a: False for a in self.agents}
            trunc = {a: False for a in self.agents}
            info = {a: {} for a in self.agents}
            return obs, rew, term, trunc, info

    frame = make_synthetic_frame(seed=42)

    env = _OneFrameEnv(frame)
    env = ss.color_reduction_v0(env, mode="B")
    env = ss.resize_v1(env, x_size=84, y_size=84)
    obs, _ = env.reset()
    supersuit_result = obs["first_0"]  # (84, 84) uint8

    hand_rolled_result = preprocess_single_frame(frame)

    assert supersuit_result.shape == hand_rolled_result.shape == (84, 84)
    np.testing.assert_array_equal(supersuit_result, hand_rolled_result)


def test_frame_stacker_matches_supersuit_frame_stack():
    import supersuit as ss
    from pettingzoo.utils.env import ParallelEnv
    import gymnasium as gym

    frames = [make_synthetic_frame(seed=s) for s in range(6)]

    class _SequenceEnv(ParallelEnv):
        metadata = {"name": "_seq_env"}

        def __init__(self, frames):
            self.possible_agents = ["first_0", "second_0"]
            self.agents = list(self.possible_agents)
            self._frames = frames
            self._t = 0

        def observation_space(self, agent):
            return gym.spaces.Box(0, 255, (256, 160, 3), dtype=np.uint8)

        def action_space(self, agent):
            return gym.spaces.Discrete(18)

        def reset(self, seed=None, options=None):
            self.agents = list(self.possible_agents)
            self._t = 0
            f = self._frames[self._t]
            return {a: f for a in self.agents}, {a: {} for a in self.agents}

        def step(self, actions):
            self._t += 1
            f = self._frames[self._t]
            obs = {a: f for a in self.agents}
            rew = {a: 0.0 for a in self.agents}
            term = {a: False for a in self.agents}
            trunc = {a: False for a in self.agents}
            info = {a: {} for a in self.agents}
            return obs, rew, term, trunc, info

    env = _SequenceEnv(frames)
    env = ss.color_reduction_v0(env, mode="B")
    env = ss.resize_v1(env, x_size=84, y_size=84)
    env = ss.frame_stack_v1(env, 4)

    obs, _ = env.reset()
    ss_result_reset = obs["first_0"]  # SuperSuit's frame_stack_v1 is HWC: (84, 84, 4)

    stacker = FrameStacker(num_stack=4)
    hand_result_reset = stacker.reset(frames[0])  # ours is CHW: (4, 84, 84)

    # compare channel-by-channel regardless of layout convention
    for c in range(4):
        np.testing.assert_array_equal(ss_result_reset[:, :, c], hand_result_reset[c])

    for t in range(1, 4):
        obs, *_ = env.step({"first_0": 0, "second_0": 0})
        ss_result = obs["first_0"]
        hand_result = stacker.push(frames[t])
        for c in range(4):
            np.testing.assert_array_equal(ss_result[:, :, c], hand_result[c])


def test_agent_indicator_appends_expected_one_hot_planes():
    stacked = np.zeros((4, 84, 84), dtype=np.uint8)
    out0 = append_agent_indicator(stacked, agent_index=0)
    out1 = append_agent_indicator(stacked, agent_index=1)
    assert out0.shape == (6, 84, 84)
    assert (out0[4] == 1).all() and (out0[5] == 0).all()
    assert (out1[4] == 0).all() and (out1[5] == 1).all()


def test_real_env_short_run_shapes_match_run_config():
    """Short real-env sanity check: raw obs from the actual combat_tank_v2
    env, run through envs/preprocessing.py, should match RunConfig.obs_shape
    channel count for the frame-stack+indicator portion."""
    from envs.factory import make_raw_env

    env = make_raw_env()
    env.reset(seed=0)
    cfg = RunConfig()

    stacker = FrameStacker(num_stack=4, size=cfg.obs_shape[1:])
    first = True
    steps = 0
    for agent in env.agent_iter():
        obs, reward, term, trunc, info = env.last()
        assert obs.shape == (256, 160, 3)
        action = None if (term or trunc) else env.action_space(agent).sample()
        env.step(action)
        if action is not None:
            stacked = stacker.reset(obs) if first else stacker.push(obs)
            first = False
            assert stacked.shape == (4, cfg.obs_shape[1], cfg.obs_shape[2])
            full = append_agent_indicator(stacked, 0)
            assert full.shape == cfg.obs_shape
        steps += 1
        if steps > 20:
            break
    env.close()
