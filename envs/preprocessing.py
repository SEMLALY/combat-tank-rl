"""
Single reusable preprocessing chain, imported identically by training
(envs/factory.py) and inference (submission/agent.py). Never re-implement
grayscale/resize/stack logic anywhere else.

Raw observation is (256, 160, 3) uint8 (verified, see config/env_config.py).
Chain: grayscale -> resize to 84x84 -> maintain a rolling stack of 4 frames
-> output (4, 84, 84) uint8 (channel-first, matches RunConfig.obs_shape).

We hand-roll this (instead of relying solely on SuperSuit at inference time)
so submission/agent.py has zero dependency on SuperSuit's vector-env wrapper
machinery -- a single-agent Agent class just needs pure numpy/opencv
functions it can call frame-by-frame.
"""
import numpy as np
import tinyscaler

from collections import deque

RAW_SHAPE = (256, 160, 3)
RESIZE_HW = (84, 84)  # (H, W)
FRAME_STACK = 4

# Must match the official template's color_reduction_v0(mode="B") and
# resize's tinyscaler call EXACTLY (verified against SuperSuit source) so
# training-time (SuperSuit-wrapped vec env) and inference-time (this module,
# used by submission/agent.py) preprocessing are bit-identical -- see
# tests/test_preprocessing_equivalence.py.
def to_grayscale(frame: np.ndarray) -> np.ndarray:
    """(H,W,3) uint8 -> blue plane, matching color_reduction_v0(mode="B")."""
    if frame.ndim == 2:
        return frame
    return np.asarray(frame)[:, :, 2]


def resize_frame(frame: np.ndarray, size=RESIZE_HW) -> np.ndarray:
    """(H, W) uint8 -> (size[0], size[1]) uint8. Matches supersuit resize_v1
    (default linear_interp=True -> tinyscaler bilinear); tinyscaler.scale
    takes size=(x, y) i.e. (W, H)."""
    h, w = size
    frame3 = frame.reshape(frame.shape + (1,))
    out = tinyscaler.scale(np.ascontiguousarray(frame3), size=(w, h), mode="bilinear")
    return out.reshape(out.shape[:2])


def preprocess_single_frame(frame: np.ndarray, size=RESIZE_HW) -> np.ndarray:
    """Raw (H, W, 3) uint8 -> preprocessed single (size[0], size[1]) uint8 frame."""
    gray = to_grayscale(frame)
    return resize_frame(gray, size)


class FrameStacker:
    """Maintains a rolling stack of FRAME_STACK preprocessed frames for one agent.

    Matches SuperSuit's frame_stack_v1 semantics EXACTLY (verified against
    its source, supersuit.utils.frame_stack.stack_init/stack_obs): on
    reset() the stack is zero-initialized and only the newest slot holds the
    first real frame (NOT duplicated across all slots, which is a common but
    different convention used elsewhere e.g. some gym Atari wrappers). push()
    shifts the stack left and appends the new frame at the end. Used
    identically in training and inference (submission/agent.py).
    """

    def __init__(self, num_stack: int = FRAME_STACK, size=RESIZE_HW):
        self.num_stack = num_stack
        self.size = size
        self._frames = deque(maxlen=num_stack)
        self._initialized = False

    def reset(self, first_frame: np.ndarray) -> np.ndarray:
        h, w = self.size
        self._frames.clear()
        for _ in range(self.num_stack - 1):
            self._frames.append(np.zeros((h, w), dtype=np.uint8))
        self._frames.append(preprocess_single_frame(first_frame, self.size))
        self._initialized = True
        return self.stacked()

    def push(self, frame: np.ndarray) -> np.ndarray:
        pp = preprocess_single_frame(frame, self.size)
        self._frames.append(pp)  # deque(maxlen) auto-drops the oldest
        return self.stacked()

    def stacked(self) -> np.ndarray:
        # (num_stack, H, W) uint8, oldest first -- matches SuperSuit frame_stack_v1
        return np.stack(self._frames, axis=0)


class TemporalFrameStacker:
    """Raw-env equivalent of ``max_observation_v0`` followed by
    ``frame_skip_v0`` and ``frame_stack_v1``.

    Call :meth:`observe_raw` after every underlying environment step, but
    call :meth:`finish_decision` only once after the repeated-action window.
    This distinction is important: max pooling sees every raw frame while
    frame stacking sees one pooled frame per policy decision.
    """

    def __init__(self, num_stack: int = FRAME_STACK, size=RESIZE_HW,
                 max_observation_frames: int = 2):
        if max_observation_frames < 1:
            raise ValueError("max_observation_frames must be positive")
        self.max_observation_frames = max_observation_frames
        self._raw_frames = deque(maxlen=max_observation_frames)
        self._stacker = FrameStacker(num_stack=num_stack, size=size)

    def reset(self, first_raw_frame: np.ndarray) -> np.ndarray:
        self._raw_frames.clear()
        self._raw_frames.append(np.asarray(first_raw_frame).copy())
        return self._stacker.reset(self._pooled_raw())

    def observe_raw(self, raw_frame: np.ndarray) -> None:
        self._raw_frames.append(np.asarray(raw_frame).copy())

    def finish_decision(self) -> np.ndarray:
        if not self._raw_frames:
            raise RuntimeError("reset() must be called before finish_decision()")
        return self._stacker.push(self._pooled_raw())

    def _pooled_raw(self) -> np.ndarray:
        if len(self._raw_frames) == 1:
            return self._raw_frames[0]
        return np.maximum.reduce(tuple(self._raw_frames))


def preprocess_raw_observation(raw_obs: np.ndarray, stacker: FrameStacker,
                                is_first: bool = False) -> np.ndarray:
    """Convenience wrapper: feed one raw (256,160,3) frame through a FrameStacker.

    is_first=True re-fills the whole stack with this frame (episode reset
    semantics), matching SuperSuit's frame_stack_v1 behavior on env.reset().
    """
    if is_first:
        return stacker.reset(raw_obs)
    return stacker.push(raw_obs)


def is_raw_observation(obs: np.ndarray) -> bool:
    """Heuristic used by submission/agent.py to auto-detect raw vs preprocessed obs."""
    return obs.dtype == np.uint8 and obs.ndim == 3 and obs.shape[-1] == 3


def is_preprocessed_observation(obs: np.ndarray, obs_shape=(FRAME_STACK, *RESIZE_HW)) -> bool:
    return tuple(obs.shape) == tuple(obs_shape)


def append_agent_indicator(stacked_chw: np.ndarray, agent_index: int, num_agents: int = 2) -> np.ndarray:
    """Mirrors supersuit.agent_indicator_v0(type_only=False)'s effect: appends
    `num_agents` constant one-hot planes (channel-first) after the frame
    stack, so a hand-rolled inference path (submission/agent.py, eval
    harness playing against a raw AEC env) produces the same channel count
    and semantics as the trained SuperSuit-wrapped vec-env, when
    WRAPPER_SPEC["agent_indicator"] is True. `agent_index` is 0 for
    first_0-style / "self" and 1 for second_0-style, matching supersuit's
    possible_agents ordering.
    """
    c, h, w = stacked_chw.shape
    indicator = np.zeros((num_agents, h, w), dtype=stacked_chw.dtype)
    indicator[agent_index] = 1
    return np.concatenate([stacked_chw, indicator], axis=0)
