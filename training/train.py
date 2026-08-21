"""
Main self-play PPO training entry point.

Rollout/checkpoint interruption policy: the on-policy PPO rollout buffer is
small (num_vec_envs * n_steps) and lives only in memory. If the process is
killed mid-rollout-collection, that partial rollout is simply discarded --
we do NOT try to persist partial trajectories. Checkpointing only happens
between a *completed* rollout-collection + PPO-update cycle, so on resume
training restarts rollout collection cleanly from the last completed
update's model weights. This trades a small amount of wasted env-steps on
crash-resume for a much simpler, more robust checkpoint format (the
alternative -- serializing partially-filled rollout buffers with their GAE
state -- adds real complexity for a use case that doesn't need it, since a
rollout is at most a few thousand steps at ~hundreds of steps/sec).
"""
import argparse
import os
import subprocess
import time

import numpy as np
import torch

from config.env_config import RunConfig, assert_wrapper_spec_confirmed
from envs.factory import make_vec_env
from training.checkpoint import CheckpointManager, TrainState
from training.opponent_pool import OpponentPool
from training.ppo import build_model, compute_gae, ppo_update, PPOHyperparams

try:
    import wandb
except ImportError:
    wandb = None


def poll_gpu_utilization() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            timeout=5,
        )
        return float(out.decode().strip().splitlines()[0])
    except Exception:
        return -1.0


def make_wandb_run(project: str, resume_run_id: str = None):
    if wandb is None:
        return None
    mode = os.environ.get("WANDB_MODE", "offline")
    try:
        run = wandb.init(project=project, mode=mode, id=resume_run_id, resume="allow" if resume_run_id else None)
        return run
    except Exception as e:
        print(f"[wandb] init failed, continuing without logging: {e!r}")
        return None


def try_wandb_sync():
    try:
        subprocess.run(["wandb", "sync", "--include-offline"], timeout=30,
                        capture_output=True)
    except Exception as e:
        print(f"[wandb] sync skipped (offline/no network?): {e!r}")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--num-vec-envs", type=int, default=None)
    ap.add_argument("--num-cpus", type=int, default=None)
    ap.add_argument("--allow-unconfirmed-wrapper", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--checkpoint-every", type=int, default=15000)
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--n-steps", type=int, default=128, help="rollout length per sub-env")
    ap.add_argument("--total-steps", type=int, default=None)
    ap.add_argument("--wandb-project", default="combat-tank-selfplay-uef",
                     help="override to distinguish restart attempts, e.g. "
                          "combat-tank-selfplay-uef-v3-freshinit-groupclip")
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = RunConfig(
        num_vec_envs=args.num_vec_envs or (2 if args.smoke_test else RunConfig().num_vec_envs),
        num_cpus=args.num_cpus or (1 if args.smoke_test else RunConfig().num_cpus),
    )

    if not args.allow_unconfirmed_wrapper and not args.smoke_test:
        assert_wrapper_spec_confirmed()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_mgr = CheckpointManager(args.ckpt_dir)
    snapshots_dir = os.path.join(args.ckpt_dir, "opponent_snapshots")

    payload = None if args.fresh else ckpt_mgr.load_latest()

    model = build_model(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=PPOHyperparams().lr)
    train_state = TrainState()
    pool = OpponentPool(snapshots_dir)

    if payload is not None:
        model.load_state_dict(payload["policy_state_dict"])
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        train_state = TrainState(**payload["train_state"])
        pool = OpponentPool.from_meta(payload["opponent_pool_meta"]) if payload["opponent_pool_meta"] else pool
        print(f"[resume] loaded checkpoint at step {payload['step']}, wandb_run_id={train_state.wandb_run_id}")
        run = make_wandb_run(args.wandb_project, resume_run_id=train_state.wandb_run_id)
        try_wandb_sync()
    else:
        run = make_wandb_run(args.wandb_project)
        if run is not None:
            train_state.wandb_run_id = run.id

    env = make_vec_env(cfg, allow_unconfirmed=args.allow_unconfirmed_wrapper or args.smoke_test)
    num_sub_envs = cfg.num_vec_envs * 2  # 2 agents per parallel env

    hp = PPOHyperparams()
    n_steps = 16 if args.smoke_test else args.n_steps
    total_steps = args.total_steps or (n_steps * num_sub_envs * (2 if args.smoke_test else 10_000))

    obs, _info = env.reset()
    start_time = time.time()
    last_gpu_poll = 0.0
    gpu_util = -1.0

    print(f"[train] device={device} num_sub_envs={num_sub_envs} n_steps={n_steps} "
          f"total_steps_target={total_steps} smoke_test={args.smoke_test}")

    try:
        while train_state.global_step < total_steps:
            # elapsed-time stop check happens only between completed cycles
            if args.max_hours is not None and (time.time() - start_time) / 3600 >= args.max_hours:
                print("[train] max-hours reached, checkpointing and exiting cleanly")
                break

            obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf = [], [], [], [], [], []
            for _ in range(n_steps):
                # env yields (N, H, W, C) uint8 (SuperSuit HWC convention);
                # model expects channel-first (N, C, H, W).
                obs_t = torch.from_numpy(np.ascontiguousarray(obs)).permute(0, 3, 1, 2).to(device)
                action, logp, value = model.act(obs_t)
                next_obs, reward, terminated, truncated, info = env.step(action.cpu().numpy())
                done = np.logical_or(terminated, truncated)

                obs_buf.append(obs_t)
                act_buf.append(action)
                logp_buf.append(logp)
                rew_buf.append(torch.from_numpy(np.asarray(reward, dtype=np.float32)).to(device))
                done_buf.append(torch.from_numpy(np.asarray(done, dtype=np.float32)).to(device))
                val_buf.append(value)

                obs = next_obs
                train_state.global_step += num_sub_envs

            with torch.no_grad():
                obs_t = torch.from_numpy(np.ascontiguousarray(obs)).permute(0, 3, 1, 2).to(device)
                _a, _lp, last_value = model.act(obs_t)

            obs_cat = torch.cat(obs_buf, dim=0)
            act_cat = torch.cat(act_buf, dim=0)
            logp_cat = torch.cat(logp_buf, dim=0)
            val_stack = torch.stack(val_buf, dim=0)
            rew_stack = torch.stack(rew_buf, dim=0)
            done_stack = torch.stack(done_buf, dim=0)

            advantages, returns = compute_gae(rew_stack, val_stack, done_stack, last_value,
                                               hp.gamma, hp.gae_lambda)
            adv_cat = advantages.reshape(-1)
            ret_cat = returns.reshape(-1)
            val_cat = val_stack.reshape(-1)

            metrics = ppo_update(model, optimizer, obs_cat, act_cat, logp_cat,
                                  adv_cat, ret_cat, val_cat, hp)
            train_state.updates += 1
            train_state.wall_clock_seconds = time.time() - start_time

            if time.time() - last_gpu_poll > 30:
                gpu_util = poll_gpu_utilization()
                last_gpu_poll = time.time()

            mean_ep_reward = float(rew_stack.mean().item())
            scoreless_rate = float((rew_stack == 0).float().mean().item())
            log_dict = {
                "train/step": train_state.global_step,
                "train/loss": metrics["loss"],
                "train/policy_loss": metrics["policy_loss"],
                "train/value_loss": metrics["value_loss"],
                "train/entropy": metrics["entropy"],
                "train/clip_fraction": metrics["clip_fraction"],
                "train/approx_kl": metrics["approx_kl"],
                "train/mean_step_reward": mean_ep_reward,
                "train/scoreless_rate_proxy": scoreless_rate,
                "system/gpu_util_pct": gpu_util,
            }
            print(f"[step {train_state.global_step}] loss={metrics['loss']:.4f} "
                  f"kl={metrics['approx_kl']:.4f} gpu={gpu_util}")
            if run is not None:
                try:
                    run.log(log_dict, step=train_state.global_step)
                except Exception as e:
                    print(f"[wandb] log failed, continuing: {e!r}")

            if train_state.global_step % max(args.checkpoint_every, n_steps * num_sub_envs) < n_steps * num_sub_envs:
                if train_state.updates % 5 == 0:
                    pool.add_snapshot(train_state.global_step, "lineage_0", model.state_dict())
                ckpt_mgr.save(
                    step=train_state.global_step,
                    policy_state=model.state_dict(),
                    optimizer_state=optimizer.state_dict(),
                    train_state=train_state,
                    opponent_pool_meta=pool.to_meta(),
                )
                print(f"[checkpoint] saved at step {train_state.global_step}")

    finally:
        ckpt_mgr.save(
            step=train_state.global_step,
            policy_state=model.state_dict(),
            optimizer_state=optimizer.state_dict(),
            train_state=train_state,
            opponent_pool_meta=pool.to_meta(),
        )
        print(f"[train] final checkpoint saved at step {train_state.global_step}")
        env.close()


if __name__ == "__main__":
    main()
