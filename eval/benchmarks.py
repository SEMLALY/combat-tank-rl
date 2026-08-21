"""
Four fixed benchmark opponents used as a floor/ceiling sanity check by
eval/harness.py:

  (a) RandomBenchmark -- uniform-random legal action every step.
  (b) HeuristicBenchmark -- simple scripted "fire when roughly in line of
      sight, else reposition" tank.
  (c) AggressiveBenchmark -- fires liberally, almost never stops to
      reposition defensively; tests whether our agent reciprocates
      movement/engagement under constant pressure.
  (d) PassiveBenchmark -- fires rarely (only on a strict alignment read),
      spends most of its time repositioning; tests whether our agent can
      actually hunt down a non-cooperative opponent rather than only
      "winning" against bots that wander into its line of fire.

Position signal used by the heuristic-family bots: `env.unwrapped.ale.getRAM()`.
combat_tank_v2 IS accessible via ALE's getRAM() (verified empirically --
`base_atari_env.ParallelAtariEnv.ale.getRAM()` returns a 128-byte array), so
we use RAM bytes rather than falling back to a raw-frame heuristic. The
exact RAM byte layout for Combat: Tank is undocumented publicly (unlike
e.g. Pong/Breakout's well-known layouts), so this heuristic does NOT claim
exact tank x/y addresses. Instead it treats RAM as an opaque 128-byte
fingerprint and uses a byte-diff proxy for "not much relative motion right
now" as a shot-opportunity signal.

BUG FOUND AND FIXED 2026-08-17: this module's docstring always claimed the
byte-diff proxy used a calibrated subset of RAM indices ("empirically
identified... cached in `_CALIBRATED_RAM_INDICES`"), but that constant never
actually existed anywhere in the code -- the shipped `act()` counted quiet
bytes across the FULL 128-byte array. Measured empirically (3000 frames,
random-action rollout): 72/128 bytes NEVER change at all during play (dead/
unused RAM regions), so a whole-array quiet-byte count is dominated by those
always-static bytes and barely moves regardless of actual game state --
median quiet-byte count was 128/128 (ALL bytes quiet) even under constant
random action-mashing. Checked what this did to each bot's actual fire rate
against the SAME calibration data: heuristic fired 68%, aggressive fired
99.6%(!), passive fired 52% of frames -- regardless of alignment, because
the signal barely varied. This is why the bots weren't offering real
resistance: they were each firing almost unconditionally, not aiming.

Fix: `_CALIBRATED_DYNAMIC_RAM_INDICES` below is the actual (now real)
calibrated subset -- the 47 bytes with std > 1.0 across the same 3000-frame
random rollout. The fire signal is now total |diff| summed over just those
bytes ("how much is actually happening", not a diluted whole-array count),
which is strongly bimodal (exactly 0 on ~50% of frames, jumping to 600+ on
the rest) rather than pinned near a ceiling -- a real, differentiable
signal. Each bot's threshold is calibrated against that distribution
instead of an arbitrary absolute number.
"""
import random

import numpy as np

# Calibrated once via a 3000-frame random-action rollout (script used for
# this is not part of the pipeline -- see the diagnosis report). The 72
# bytes NOT in this list never changed at all in that rollout and are
# excluded so they can't dilute the signal.
_CALIBRATED_DYNAMIC_RAM_INDICES = np.array([
    6, 13, 14, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 36, 37, 38, 39, 40,
    41, 42, 43, 44, 45, 46, 47, 48, 49, 61, 62, 63, 64, 65, 66, 67, 68, 69,
    70, 71, 72, 73, 74, 75, 76, 84, 93, 122, 124,
])


def _motion(ram: np.ndarray, prev_ram: np.ndarray) -> int:
    """Total |diff| across just the calibrated dynamic bytes -- a real,
    bimodal 'how much is happening right now' signal (~0 on genuinely still
    frames, 600+ once anything moves), unlike a whole-128-byte quiet count."""
    diff = np.abs(ram[_CALIBRATED_DYNAMIC_RAM_INDICES].astype(np.int16)
                   - prev_ram[_CALIBRATED_DYNAMIC_RAM_INDICES].astype(np.int16))
    return int(diff.sum())


class RandomBenchmark:
    name = "random"

    def __init__(self, n_actions: int = 18, seed: int = None):
        self.n_actions = n_actions
        self.rng = random.Random(seed)

    def reset(self):
        pass

    def act(self, observation=None, ram: np.ndarray = None) -> int:
        return self.rng.randrange(self.n_actions)


class HeuristicBenchmark:
    """Fires when the calibrated RAM motion signal suggests things have
    settled (~"lined up"); otherwise cycles through movement actions to
    reposition. See module docstring for the caveat on RAM byte semantics
    and the 2026-08-17 fix (calibrated dynamic-byte motion magnitude,
    replacing a whole-128-byte quiet count that was diluted by 72 always-
    static bytes and barely varied with actual game state).
    """
    name = "heuristic"

    # combat_tank_v2 (Discrete(18)) action layout follows the standard Atari
    # joystick+fire minimal set; index 1 is FIRE and indices for movement
    # directions follow ALE's standard 18-action full action set.
    FIRE = 1
    # UP(2)/DOWN(5) confirmed no-ops in this Combat:Tank variant (see
    # scripts/verify_action_space.py) -- excluded, fixed 2026-08-17 (was
    # wasting 2/8 cycle slots doing nothing; Aggressive/PassiveBenchmark
    # already excluded these when first written).
    MOVE_ACTIONS = [3, 4, 6, 7, 8, 9]
    MOTION_THRESHOLD = 300  # calibrated: ~68th percentile of real motion (moderate bar)
    FIRE_COOLDOWN = 5

    def __init__(self, seed: int = None, still_threshold: int = None):
        self.rng = random.Random(seed)
        self._prev_ram = None
        self.motion_threshold = still_threshold if still_threshold is not None else self.MOTION_THRESHOLD
        self._move_cycle_idx = self.rng.randrange(len(self.MOVE_ACTIONS))
        self._steps_since_fire = self.FIRE_COOLDOWN

    def reset(self):
        self._prev_ram = None
        self._move_cycle_idx = self.rng.randrange(len(self.MOVE_ACTIONS))
        self._steps_since_fire = self.FIRE_COOLDOWN

    def act(self, observation=None, ram: np.ndarray = None) -> int:
        self._steps_since_fire += 1
        if ram is None:
            # No RAM access available (e.g. wrapped vec-env at inference) --
            # degrade gracefully to a weak random-with-fire-bias policy.
            return self.FIRE if self.rng.random() < 0.15 else self.rng.randrange(18)

        if self._prev_ram is None:
            self._prev_ram = ram.copy()
            return self.rng.randrange(18)

        motion = _motion(ram, self._prev_ram)
        self._prev_ram = ram.copy()

        if motion <= self.motion_threshold and self._steps_since_fire >= self.FIRE_COOLDOWN:
            self._steps_since_fire = 0
            return self.FIRE

        # Otherwise reposition: cycle through movement actions rather than
        # pure random, so it visibly "seeks cover" rather than jittering.
        self._move_cycle_idx = (self._move_cycle_idx + 1) % len(self.MOVE_ACTIONS)
        return self.MOVE_ACTIONS[self._move_cycle_idx]


class AggressiveBenchmark:
    """Same calibrated RAM motion signal as HeuristicBenchmark (see module
    docstring), tuned toward constant pressure: a much looser motion
    threshold (fires far more readily, negligible cooldown) and, when not
    firing, always cycles forward through movement rather than pausing --
    never idles, never plays defensively.
    """
    name = "aggressive"

    FIRE = 1
    MOVE_ACTIONS = [3, 4, 6, 7, 8, 9]  # left/right + diagonals only (UP/DOWN
    # are confirmed no-ops in this Combat:Tank variant -- see
    # scripts/verify_action_space.py -- so they're excluded here rather than
    # wasting cycle slots doing nothing, unlike the original HeuristicBenchmark.
    MOTION_THRESHOLD = 900  # calibrated: ~90th percentile (fires almost whenever)
    FIRE_COOLDOWN = 1  # effectively no cooldown -- constant pressure by design

    def __init__(self, seed: int = None, still_threshold: int = None):
        self.rng = random.Random(seed)
        self._prev_ram = None
        self.motion_threshold = still_threshold if still_threshold is not None else self.MOTION_THRESHOLD
        self._move_cycle_idx = self.rng.randrange(len(self.MOVE_ACTIONS))
        self._steps_since_fire = self.FIRE_COOLDOWN

    def reset(self):
        self._prev_ram = None
        self._move_cycle_idx = self.rng.randrange(len(self.MOVE_ACTIONS))
        self._steps_since_fire = self.FIRE_COOLDOWN

    def act(self, observation=None, ram: np.ndarray = None) -> int:
        self._steps_since_fire += 1
        if ram is None:
            return self.FIRE if self.rng.random() < 0.5 else self.rng.randrange(18)

        if self._prev_ram is None:
            self._prev_ram = ram.copy()
            return self.FIRE

        motion = _motion(ram, self._prev_ram)
        self._prev_ram = ram.copy()

        if motion <= self.motion_threshold and self._steps_since_fire >= self.FIRE_COOLDOWN:
            self._steps_since_fire = 0
            return self.FIRE

        self._move_cycle_idx = (self._move_cycle_idx + 1) % len(self.MOVE_ACTIONS)
        return self.MOVE_ACTIONS[self._move_cycle_idx]


class PassiveBenchmark:
    """Mirror image of AggressiveBenchmark: a strict motion threshold (only
    fires when things have genuinely gone still) plus a long cooldown
    between shots, and otherwise always repositions -- approximates a
    defensive, cover-seeking tank rather than one that stands and trades
    shots. The strict threshold alone isn't enough to make it fire rarely
    (real motion is strongly bimodal -- exactly 0 on ~50% of frames even
    under pure-random play -- so an exact-stillness check alone still
    triggers about half the time); the cooldown is what actually keeps its
    fire rate low, which is the real-world behavior "fires rarely" needs.
    """
    name = "passive"

    FIRE = 1
    MOVE_ACTIONS = [3, 4, 6, 7, 8, 9]
    # MOTION_THRESHOLD=0 (only exact stillness) combined with a long cooldown
    # was too strict specifically in mirror matches -- two equally-cautious
    # passive bots essentially never landed a shot at all (confirmed 6/6
    # scoreless mirror episodes under billiard_hit=True, where scoring is
    # otherwise readily observable). Loosened slightly so it still fires far
    # less often than heuristic/aggressive, just not at a rate close to zero.
    MOTION_THRESHOLD = 8
    FIRE_COOLDOWN = 10
    # Escape valve for a real deadlock found during verification: since this
    # bot ALWAYS moves when not firing, and "fire" requires things to look
    # still, two passive bots facing each other can keep each other's motion
    # reading perpetually nonzero forever -- confirmed empirically (0 fires
    # from either side across a full 8181-step mirror episode before this
    # was added). Force a shot after a long stretch with no fire at all,
    # regardless of the motion reading, so it can never fully deadlock.
    FORCE_FIRE_AFTER = 200

    def __init__(self, seed: int = None, still_threshold: int = None):
        self.rng = random.Random(seed)
        self._prev_ram = None
        self.motion_threshold = still_threshold if still_threshold is not None else self.MOTION_THRESHOLD
        self._move_cycle_idx = self.rng.randrange(len(self.MOVE_ACTIONS))
        self._steps_since_fire = self.FIRE_COOLDOWN

    def reset(self):
        self._prev_ram = None
        self._move_cycle_idx = self.rng.randrange(len(self.MOVE_ACTIONS))
        self._steps_since_fire = self.FIRE_COOLDOWN

    def act(self, observation=None, ram: np.ndarray = None) -> int:
        self._steps_since_fire += 1
        if ram is None:
            return self.FIRE if self.rng.random() < 0.05 else self.rng.randrange(18)

        if self._prev_ram is None:
            self._prev_ram = ram.copy()
            self._move_cycle_idx = (self._move_cycle_idx + 1) % len(self.MOVE_ACTIONS)
            return self.MOVE_ACTIONS[self._move_cycle_idx]

        motion = _motion(ram, self._prev_ram)
        self._prev_ram = ram.copy()

        if self._steps_since_fire >= self.FORCE_FIRE_AFTER:
            self._steps_since_fire = 0
            return self.FIRE

        if motion <= self.motion_threshold and self._steps_since_fire >= self.FIRE_COOLDOWN:
            self._steps_since_fire = 0
            return self.FIRE

        self._move_cycle_idx = (self._move_cycle_idx + 1) % len(self.MOVE_ACTIONS)
        return self.MOVE_ACTIONS[self._move_cycle_idx]


def get_ram(env) -> np.ndarray:
    """Best-effort RAM fetch from a PettingZoo AEC/parallel combat_tank_v2 env."""
    base = getattr(env, "unwrapped", env)
    ale = getattr(base, "ale", None)
    if ale is None:
        return None
    return ale.getRAM()


BENCHMARKS = {
    "random": RandomBenchmark,
    "heuristic": HeuristicBenchmark,
    "aggressive": AggressiveBenchmark,
    "passive": PassiveBenchmark,
}
