"""
Standalone profiling: brief PPO-style rollout collection bursts at
num_vec_envs in {4, 8, 12}, num_cpus around 6-8, measuring steps/sec and
sampling GPU utilization via nvidia-smi during each burst. Prints a
comparison table + recommendation. Run directly: python scripts/profile_vec_envs.py
"""
import subprocess
import sys
import time
from statistics import mean

import numpy as np
import torch

sys.path.insert(0, ".")

from config.env_config import RunConfig
from envs.factory import make_vec_env
from training.ppo import build_model


def sample_gpu_util():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            timeout=5,
        )
        return float(out.decode().strip().splitlines()[0])
    except Exception:
        return None


def burst(num_vec_envs: int, num_cpus: int, duration_s: float = 60.0, n_steps: int = 32):
    cfg = RunConfig(num_vec_envs=num_vec_envs, num_cpus=num_cpus)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = make_vec_env(cfg, allow_unconfirmed=True)
    model = build_model(cfg).to(device)
    num_sub_envs = num_vec_envs * 2

    obs, _info = env.reset()
    gpu_samples = []
    total_steps = 0
    start = time.time()
    last_sample = start

    while time.time() - start < duration_s:
        for _ in range(n_steps):
            obs_t = torch.from_numpy(np.ascontiguousarray(obs)).permute(0, 3, 1, 2).to(device)
            with torch.no_grad():
                action, _logp, _value = model.act(obs_t)
            obs, reward, terminated, truncated, info = env.step(action.cpu().numpy())
            total_steps += num_sub_envs
        if time.time() - last_sample > 5:
            g = sample_gpu_util()
            if g is not None:
                gpu_samples.append(g)
            last_sample = time.time()
        if time.time() - start >= duration_s:
            break

    elapsed = time.time() - start
    env.close()
    return {
        "num_vec_envs": num_vec_envs,
        "num_cpus": num_cpus,
        "steps_per_sec": total_steps / elapsed,
        "gpu_util_mean": mean(gpu_samples) if gpu_samples else None,
        "elapsed_s": elapsed,
    }


def main():
    configs = [
        (4, 6), (4, 8),
        (8, 6), (8, 8),
        (12, 6), (12, 8),
    ]
    duration_s = 60.0
    results = []
    for nve, ncpu in configs:
        print(f"[profile] burst num_vec_envs={nve} num_cpus={ncpu} for {duration_s}s ...")
        try:
            r = burst(nve, ncpu, duration_s=duration_s)
        except Exception as e:
            print(f"  FAILED: {e!r}")
            continue
        results.append(r)
        print(f"  -> {r['steps_per_sec']:.1f} steps/sec, gpu_util={r['gpu_util_mean']}")

    print("\n=== SUMMARY ===")
    print(f"{'num_vec_envs':>12} {'num_cpus':>9} {'steps/sec':>12} {'gpu_util%':>10}")
    for r in results:
        gpu = f"{r['gpu_util_mean']:.1f}" if r["gpu_util_mean"] is not None else "n/a"
        print(f"{r['num_vec_envs']:>12} {r['num_cpus']:>9} {r['steps_per_sec']:>12.1f} {gpu:>10}")

    if results:
        best = max(results, key=lambda r: r["steps_per_sec"])
        print(f"\nRecommendation: num_vec_envs={best['num_vec_envs']}, "
              f"num_cpus={best['num_cpus']} ({best['steps_per_sec']:.1f} steps/sec).")
        print("Note: on a 4GB laptop GPU, the CNN forward/backward pass is likely "
              "the bottleneck rather than env stepping once num_vec_envs is large "
              "enough to keep the CPU env workers from starving the GPU -- if "
              "steps/sec plateaus going from 8->12 envs, prefer the smaller count "
              "to leave headroom for other processes.")


if __name__ == "__main__":
    main()
