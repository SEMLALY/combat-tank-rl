"""
Interruption-safe checkpointing.

Design constraints (from spec):
  - Safe to kill at ANY point, including mid-write, including hard power loss.
    -> every write goes to a temp file in the same directory, then os.replace()
       (atomic rename on both POSIX and Windows/NTFS) onto the final name.
       A killed process can leave a stray .tmp file but can NEVER leave a
       half-written "latest" checkpoint, because the rename is the only
       operation that makes the new file visible under the real name.
  - Resume must be a pure function of "what's on disk", no manual bookkeeping.
  - Keep last N + best-so-far only, with a disk-space guard.
"""
import glob
import json
import os
import shutil
import tempfile
import time
from dataclasses import dataclass, asdict
from typing import Optional

import torch


@dataclass
class TrainState:
    global_step: int = 0
    updates: int = 0
    wall_clock_seconds: float = 0.0
    wandb_run_id: Optional[str] = None
    best_eval_score: float = float("-inf")


class CheckpointManager:
    def __init__(self, ckpt_dir: str, keep_last: int = 5, min_free_gb: float = 2.0):
        self.ckpt_dir = ckpt_dir
        self.keep_last = keep_last
        self.min_free_gb = min_free_gb
        os.makedirs(ckpt_dir, exist_ok=True)

    # ---------- atomic write ----------
    def _atomic_save(self, obj: dict, final_path: str):
        self._check_disk_space()
        # NOTE: torch 2.6's zip writer (inline_container.cc) rejects filenames
        # starting with "." ("invalid file name") -- verified empirically.
        # Use a non-dotfile prefix so torch.save() doesn't hard-fail; it's
        # still an obviously-temp name and still swept by _rotate()'s cleanup.
        fd, tmp_path = tempfile.mkstemp(dir=self.ckpt_dir, prefix="tmp_ckpt_")
        os.close(fd)
        try:
            torch.save(obj, tmp_path)
            os.replace(tmp_path, final_path)  # atomic on NTFS and POSIX
        except BaseException:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

    def _check_disk_space(self):
        total, used, free = shutil.disk_usage(self.ckpt_dir)
        free_gb = free / (1024 ** 3)
        if free_gb < self.min_free_gb:
            raise RuntimeError(
                f"Disk critically low ({free_gb:.2f} GB free < {self.min_free_gb} GB "
                f"threshold) in {self.ckpt_dir}. Halting before writing a checkpoint "
                f"to avoid a truncated write. Free up space and resume."
            )

    # ---------- save ----------
    def save(self, step: int, policy_state, optimizer_state, train_state: TrainState,
              opponent_pool_meta: dict, extra: dict = None, is_best: bool = False):
        payload = {
            "step": step,
            "policy_state_dict": policy_state,
            "optimizer_state_dict": optimizer_state,
            "train_state": asdict(train_state),
            "opponent_pool_meta": opponent_pool_meta,
            "extra": extra or {},
            "saved_at_unix": time.time(),
        }
        final_path = os.path.join(self.ckpt_dir, f"ckpt_{step:012d}.pt")
        self._atomic_save(payload, final_path)

        latest_path = os.path.join(self.ckpt_dir, "latest.pt")
        self._atomic_save(payload, latest_path)

        if is_best:
            best_path = os.path.join(self.ckpt_dir, "best.pt")
            self._atomic_save(payload, best_path)

        self._write_status(step, train_state, final_path)
        self._rotate()
        return final_path

    def _rotate(self):
        numbered = sorted(
            glob.glob(os.path.join(self.ckpt_dir, "ckpt_*.pt")),
            key=lambda p: os.path.getmtime(p),
        )
        stale = numbered[:-self.keep_last] if len(numbered) > self.keep_last else []
        for p in stale:
            try:
                os.remove(p)
            except FileNotFoundError:
                pass
        # sweep any orphaned temp files from a killed write
        for p in glob.glob(os.path.join(self.ckpt_dir, "tmp_ckpt_*")):
            try:
                os.remove(p)
            except FileNotFoundError:
                pass

    def _write_status(self, step: int, train_state: TrainState, ckpt_path: str):
        status = {
            "last_step": step,
            "last_checkpoint": ckpt_path,
            "wall_clock_hours_trained": round(train_state.wall_clock_seconds / 3600, 3),
            "wandb_run_id": train_state.wandb_run_id,
            "best_eval_score": train_state.best_eval_score,
            "timestamp_unix": time.time(),
            "timestamp_human": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        status_path = os.path.join(self.ckpt_dir, "status.json")
        tmp = status_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(status, f, indent=2)
        os.replace(tmp, status_path)

    # ---------- resume ----------
    def latest_checkpoint_path(self) -> Optional[str]:
        p = os.path.join(self.ckpt_dir, "latest.pt")
        return p if os.path.exists(p) else None

    def load_latest(self, map_location="cpu"):
        path = self.latest_checkpoint_path()
        if path is None:
            return None
        try:
            return torch.load(path, map_location=map_location, weights_only=False)
        except Exception as e:
            # latest.pt itself is corrupt (should be near-impossible given atomic
            # rename, but guard anyway) -- fall back to the newest numbered ckpt.
            numbered = sorted(
                glob.glob(os.path.join(self.ckpt_dir, "ckpt_*.pt")),
                key=lambda p: os.path.getmtime(p),
                reverse=True,
            )
            for p in numbered:
                try:
                    return torch.load(p, map_location=map_location, weights_only=False)
                except Exception:
                    continue
            raise RuntimeError(
                f"latest.pt is unreadable ({e!r}) and no readable numbered "
                f"checkpoint was found in {self.ckpt_dir}."
            )
