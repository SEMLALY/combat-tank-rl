"""
Diagnostic (not part of the training pipeline): forces the trained agent's
side through each of the 18 discrete actions one at a time from a fresh
reset, holding the opponent at NOOP, and reports how much the RAM state
changes per action. Used to rule out an action-index mislabeling as the
cause of stagnant-looking movement -- if two "different" actions produce
near-identical RAM deltas, that's a real red flag; if all 18 produce
distinct, sensible-magnitude deltas, the action space is wired correctly
and the stagnation is a policy/learning issue, not a plumbing bug.
"""
import numpy as np

from config.env_config import ENV_KWARGS
from envs.factory import make_raw_env
from eval.benchmarks import get_ram

MEANINGS = ["NOOP", "FIRE", "UP", "RIGHT", "LEFT", "DOWN", "UPRIGHT", "UPLEFT",
            "DOWNRIGHT", "DOWNLEFT", "UPFIRE", "RIGHTFIRE", "LEFTFIRE", "DOWNFIRE",
            "UPRIGHTFIRE", "UPLEFTFIRE", "DOWNRIGHTFIRE", "DOWNLEFTFIRE"]


def run_probe(agent_name="first_0", n_repeat=6):
    other = "second_0" if agent_name == "first_0" else "first_0"
    results = {}
    for action_idx, name in enumerate(MEANINGS):
        env = make_raw_env(ENV_KWARGS)
        env.reset(seed=0)
        ram_before = None
        ram_after = None
        for step_i in range(n_repeat):
            for agent in env.agents:
                pass
            a = env.agent_selection
            obs, reward, term, trunc, info = env.last()
            if term or trunc:
                act = None
            elif a == agent_name:
                act = action_idx
                if step_i == 0:
                    ram_before = get_ram(env).copy()
            else:
                act = 0  # opponent holds NOOP
            env.step(act)
        ram_after = get_ram(env).copy()
        env.close()
        delta = np.abs(ram_after.astype(int) - ram_before.astype(int))
        changed_bytes = np.where(delta > 0)[0]
        results[name] = {
            "action_idx": action_idx,
            "n_bytes_changed": len(changed_bytes),
            "changed_byte_indices": changed_bytes.tolist(),
            "total_delta": int(delta.sum()),
        }
    return results


if __name__ == "__main__":
    res = run_probe()
    print(f"{'action':16s} {'idx':>3s} {'bytes_changed':>13s} {'total_delta':>11s}  changed_indices")
    for name, r in res.items():
        print(f"{name:16s} {r['action_idx']:3d} {r['n_bytes_changed']:13d} {r['total_delta']:11d}  {r['changed_byte_indices'][:12]}")

    # Group by identical changed-byte-index signature -- actions with the
    # exact same footprint are suspicious (could indicate aliasing).
    from collections import defaultdict
    groups = defaultdict(list)
    for name, r in res.items():
        groups[tuple(r["changed_byte_indices"])].append(name)
    print("\n=== actions sharing an identical RAM-byte footprint ===")
    any_dupe = False
    for sig, names in groups.items():
        if len(names) > 1:
            any_dupe = True
            print(f"  {names}: bytes {sig}")
    if not any_dupe:
        print("  none -- every action has a distinct RAM footprint")
