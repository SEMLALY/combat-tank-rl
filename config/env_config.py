"""
Single source of truth for env params and preprocessing/wrapper stack.

CONFIRMED (per user, 2026-08-17):
    has_maze=True, is_invisible=False, billiard_hit=False
    billiard_hit=False (changed from True on 2026-08-17): ricochet/bounced-wall
    shots should never count, so the wall-bounce credit mechanic billiard_hit
    enables is out of scope entirely -- direct line-of-sight-only hits are the
    intended rule, and billiard_hit=False matches that with no extra wrapper
    logic needed to suppress ricochet credit.
    NOTE: billiard_hit selects a different ALE ROM mode number outright
    (start_mapping in pettingzoo's combat_tank.py: mode 9 -> mode 2 for this
    has_maze/is_invisible combination), not a soft physics flag -- raw pixels
    differ ~85% at reset. Verified empirically this is a solid-color background
    palette swap only (dark blue -> olive): maze wall positions, tank spawn
    positions and obstacle layout are pixel-identical once grayscale+resize
    preprocessing is applied (the actual wrapper_spec pipeline the CNN sees).
    obs shape and action space (Discrete(18)) are unaffected. Existing
    checkpoints remain structurally loadable and were judged safe to
    warm-start from under the new mode rather than requiring a fresh run --
    see 2026-08-17 diagnosis report for the full compatibility check.

    NOTE: observed maze layout has fewer/smaller obstacles than the stock
    has_maze=True preset visually suggests. has_maze is a boolean, not a density
    knob -- there is no PettingZoo param to thin the maze out. If the instructor
    confirms a different/denser layout is expected, that would mean the eval env
    is NOT stock atari/combat_tank-v2 and this file must be revisited. Flagged,
    not blocking.

    Raw per-agent observation shape verified 2026-08-16 via
    `combat_tank_v2.env(**ENV_KWARGS).reset(); env.last()`: (256, 160, 3) uint8,
    NOT the generic Atari (210, 160, 3) template shape. Everything downstream
    (envs/preprocessing.py's resize step, submission/agent.py's raw-vs-preprocessed
    auto-detect) targets 256x160 raw, not 210x160.

UNVERIFIED (carried over from Boxing as a placeholder, NOT confirmed for Combat):
    WRAPPER_SPEC below. This caused a 47% scoreless-rate blowup last time because
    training and eval preprocessing silently diverged. Treat every value in
    WRAPPER_SPEC as a guess until the instructor/competition doc is checked.
    Everything that reads WRAPPER_SPEC must go through this file -- never hardcode
    frame_skip/resize/stack elsewhere.
"""
from dataclasses import dataclass, field


WRAPPER_SPEC_CONFIRMED = True  # confirmed from the supplied tournament template

ENV_ID = "combat_tank_v2"  # pettingzoo.atari.combat_tank_v2

ENV_KWARGS = dict(
    has_maze=True,
    is_invisible=False,
    billiard_hit=False,
)

WRAPPER_SPEC = dict(
    frame_skip=4,
    max_observation=True,   # 2-frame max-pool over the skip window
    grayscale=True,
    resize=(84, 84),
    frame_stack=4,
    agent_indicator=True,   # SuperSuit agent_indicator_v0 -- encodes which side you are
    clip_reward=True,       # sign(reward) in {-1, 0, 1}
    color_reduction_mode="B",  # official template: blue channel only
)


@dataclass(frozen=True)
class RunConfig:
    env_id: str = ENV_ID
    env_kwargs: dict = field(default_factory=lambda: dict(ENV_KWARGS))
    wrapper_spec: dict = field(default_factory=lambda: dict(WRAPPER_SPEC))
    num_vec_envs: int = 8
    num_cpus: int = 7
    # (channels, H, W) after preprocessing, per agent. Empirically verified
    # 2026-08-16 against the actual WRAPPER_SPEC stack: grayscale + frame_stack=4
    # gives 4 channels, agent_indicator_v0 appends 2 more (one-hot side channels)
    # -> SuperSuit reports (84, 84, 6) HWC. train.py transposes HWC->CHW before
    # feeding the model, so obs_shape here is channel-first (6, 84, 84). If
    # agent_indicator is later set to False once WRAPPER_SPEC is confirmed,
    # this must drop back to (4, 84, 84) and envs/preprocessing.py's
    # FrameStacker-only path (used by submission/agent.py, which has no
    # SuperSuit agent_indicator equivalent) needs revisiting either way -- see
    # submission/agent.py's module docstring.
    obs_shape: tuple = (6, 84, 84)
    n_actions: int = 18


def assert_wrapper_spec_confirmed():
    if not WRAPPER_SPEC_CONFIRMED:
        raise RuntimeError(
            "WRAPPER_SPEC in config/env_config.py is an UNVERIFIED placeholder "
            "carried over from the Boxing project. A real training run must not "
            "start until this is checked against the official Combat: Tank "
            "evaluation wrapper stack (frame_skip, max_observation, "
            "agent_indicator, clip_reward) and WRAPPER_SPEC_CONFIRMED is set to "
            "True in this file. Smoke tests / profiling bursts may bypass this "
            "via allow_unconfirmed=True, but no long unattended run should."
        )
