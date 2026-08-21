"""
Diagnostic (not part of the training pipeline, does not touch training):
runs each scripted bot (heuristic/aggressive/passive) vs. random and vs.
itself, reporting scoreless-rate, movement-frac, mean reward diff, and fire
rate -- used to confirm eval/benchmarks.py's 2026-08-17 fix (calibrated
dynamic-byte motion signal + fire cooldowns, replacing a diluted whole-128-
byte quiet count that made every bot fire almost unconditionally).

Includes a frozen copy of the OLD (pre-fix) bot logic so before/after can be
measured with the exact same methodology in one script, since this project
has no git history to diff against.
"""
import argparse
from collections import Counter

import numpy as np

from config.env_config import ENV_KWARGS
from envs.factory import make_raw_env
from eval.benchmarks import BENCHMARKS, get_ram, RandomBenchmark

INERT_ACTIONS = {0, 2, 5}


# ---------------- frozen pre-fix logic, for before/after comparison ----------------
import random as _random


class OldHeuristicBenchmark:
    name = "heuristic_OLD"
    FIRE = 1
    MOVE_ACTIONS = [2, 3, 4, 5, 6, 7, 8, 9]

    def __init__(self, seed=None, still_threshold=6):
        self.rng = _random.Random(seed)
        self._prev_ram = None
        self.still_threshold = still_threshold
        self._move_cycle_idx = 0

    def reset(self):
        self._prev_ram = None
        self._move_cycle_idx = 0

    def act(self, observation=None, ram=None):
        if ram is None:
            return self.FIRE if self.rng.random() < 0.15 else self.rng.randrange(18)
        if self._prev_ram is None:
            self._prev_ram = ram.copy()
            return self.rng.randrange(18)
        diff = np.abs(ram.astype(np.int16) - self._prev_ram.astype(np.int16))
        self._prev_ram = ram.copy()
        quiet_bytes = int((diff < 2).sum())
        if quiet_bytes >= (128 - self.still_threshold):
            return self.FIRE
        self._move_cycle_idx = (self._move_cycle_idx + 1) % len(self.MOVE_ACTIONS)
        return self.MOVE_ACTIONS[self._move_cycle_idx]


class OldAggressiveBenchmark:
    name = "aggressive_OLD"
    FIRE = 1
    MOVE_ACTIONS = [3, 4, 6, 7, 8, 9]

    def __init__(self, seed=None, still_threshold=20):
        self.rng = _random.Random(seed)
        self._prev_ram = None
        self.still_threshold = still_threshold
        self._move_cycle_idx = 0

    def reset(self):
        self._prev_ram = None
        self._move_cycle_idx = 0

    def act(self, observation=None, ram=None):
        if ram is None:
            return self.FIRE if self.rng.random() < 0.5 else self.rng.randrange(18)
        if self._prev_ram is None:
            self._prev_ram = ram.copy()
            return self.FIRE
        diff = np.abs(ram.astype(np.int16) - self._prev_ram.astype(np.int16))
        self._prev_ram = ram.copy()
        quiet_bytes = int((diff < 2).sum())
        if quiet_bytes >= (128 - self.still_threshold):
            return self.FIRE
        self._move_cycle_idx = (self._move_cycle_idx + 1) % len(self.MOVE_ACTIONS)
        return self.MOVE_ACTIONS[self._move_cycle_idx]


class OldPassiveBenchmark:
    name = "passive_OLD"
    FIRE = 1
    MOVE_ACTIONS = [3, 4, 6, 7, 8, 9]

    def __init__(self, seed=None, still_threshold=2):
        self.rng = _random.Random(seed)
        self._prev_ram = None
        self.still_threshold = still_threshold
        self._move_cycle_idx = 0

    def reset(self):
        self._prev_ram = None
        self._move_cycle_idx = 0

    def act(self, observation=None, ram=None):
        if ram is None:
            return self.FIRE if self.rng.random() < 0.05 else self.rng.randrange(18)
        if self._prev_ram is None:
            self._prev_ram = ram.copy()
            self._move_cycle_idx = (self._move_cycle_idx + 1) % len(self.MOVE_ACTIONS)
            return self.MOVE_ACTIONS[self._move_cycle_idx]
        diff = np.abs(ram.astype(np.int16) - self._prev_ram.astype(np.int16))
        self._prev_ram = ram.copy()
        quiet_bytes = int((diff < 2).sum())
        if quiet_bytes >= (128 - self.still_threshold):
            return self.FIRE
        self._move_cycle_idx = (self._move_cycle_idx + 1) % len(self.MOVE_ACTIONS)
        return self.MOVE_ACTIONS[self._move_cycle_idx]


OLD_BOTS = {"heuristic": OldHeuristicBenchmark, "aggressive": OldAggressiveBenchmark,
            "passive": OldPassiveBenchmark}
# -------------------------------------------------------------------------------


def play(bot_a_cls, bot_b_cls, seed, max_steps=8181):
    env = make_raw_env(ENV_KWARGS)
    env.reset(seed=seed)
    bot_a = bot_a_cls(seed=seed)
    bot_b = bot_b_cls(seed=seed + 1000)
    bot_a.reset()
    bot_b.reset()
    rewards = {"first_0": 0.0, "second_0": 0.0}
    fire_count = {"first_0": 0, "second_0": 0}
    move_count = {"first_0": 0, "second_0": 0}
    n_steps = {"first_0": 0, "second_0": 0}
    for agent in env.agent_iter():
        obs, reward, term, trunc, info = env.last()
        rewards[agent] += reward
        if term or trunc:
            action = None
        else:
            bot = bot_a if agent == "first_0" else bot_b
            ram = get_ram(env)
            action = bot.act(observation=obs, ram=ram)
            n_steps[agent] += 1
            if action == 1:
                fire_count[agent] += 1
            elif action not in INERT_ACTIONS:
                move_count[agent] += 1
        env.step(action)
        if n_steps["first_0"] >= max_steps:
            break
    env.close()
    return rewards, fire_count, move_count, n_steps


def run_diagnostic(bot_name, bot_cls, n_episodes=4):
    print(f"\n=== {bot_name} vs random ===")
    diffs, scoreless, fire_fracs, move_fracs = [], 0, [], []
    for i in range(n_episodes):
        rewards, fire_count, move_count, n_steps = play(bot_cls, RandomBenchmark, seed=i)
        diff = rewards["first_0"] - rewards["second_0"]
        diffs.append(diff)
        if rewards["first_0"] == 0 and rewards["second_0"] == 0:
            scoreless += 1
        fire_fracs.append(fire_count["first_0"] / max(n_steps["first_0"], 1))
        move_fracs.append(move_count["first_0"] / max(n_steps["first_0"], 1))
    print(f"  mean_diff={np.mean(diffs):+.2f}  scoreless_rate={scoreless/n_episodes:.2f}  "
          f"fire_frac={np.mean(fire_fracs):.3f}  move_frac={np.mean(move_fracs):.3f}")

    print(f"=== {bot_name} vs itself (mirror) ===")
    diffs, scoreless, fire_fracs = [], 0, []
    for i in range(n_episodes):
        rewards, fire_count, move_count, n_steps = play(bot_cls, bot_cls, seed=i)
        diff = rewards["first_0"] - rewards["second_0"]
        diffs.append(diff)
        if rewards["first_0"] == 0 and rewards["second_0"] == 0:
            scoreless += 1
        fire_fracs.append(fire_count["first_0"] / max(n_steps["first_0"], 1))
    print(f"  mean_diff={np.mean(diffs):+.2f}  scoreless_rate={scoreless/n_episodes:.2f}  "
          f"fire_frac={np.mean(fire_fracs):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=["old", "new", "both"], default="both")
    ap.add_argument("--episodes", type=int, default=4)
    args = ap.parse_args()

    if args.which in ("old", "both"):
        print("\n########## OLD (pre-fix) BOT LOGIC ##########")
        for name, cls in OLD_BOTS.items():
            run_diagnostic(f"{name}_OLD", cls, args.episodes)

    if args.which in ("new", "both"):
        print("\n########## NEW (fixed) BOT LOGIC ##########")
        for name in ["heuristic", "aggressive", "passive"]:
            run_diagnostic(name, BENCHMARKS[name], args.episodes)


if __name__ == "__main__":
    main()
