"""
Frozen-snapshot self-play opponent pool.

Supports multiple independently-seeded "lineages" (only one active initially,
structured for 2-3). Snapshot weights are stored as separate .pt files on
disk (referenced by path in the pool metadata dict), NOT inlined into the
main training checkpoint payload -- CheckpointManager.save() takes
opponent_pool_meta as a small JSON-able dict; call
OpponentPool.save_snapshots_dir() separately so large weight blobs don't
bloat every checkpoint write.
"""
import os
import random
import time
from dataclasses import dataclass, field
from typing import Optional

import torch


@dataclass
class Snapshot:
    step: int
    lineage_id: str
    path: str
    added_at: float = field(default_factory=time.time)


class OpponentPool:
    def __init__(self, snapshots_dir: str, recency_halflife_snapshots: float = 8.0):
        self.snapshots_dir = snapshots_dir
        os.makedirs(snapshots_dir, exist_ok=True)
        self.recency_halflife_snapshots = recency_halflife_snapshots
        self.snapshots: list[Snapshot] = []

    # ---------- add ----------
    def add_snapshot(self, step: int, lineage_id: str, state_dict: dict) -> Snapshot:
        fname = f"snap_{lineage_id}_{step:012d}.pt"
        path = os.path.join(self.snapshots_dir, fname)
        tmp = path + ".tmp"
        torch.save(state_dict, tmp)
        os.replace(tmp, path)  # atomic, same guarantee as CheckpointManager
        snap = Snapshot(step=step, lineage_id=lineage_id, path=path)
        self.snapshots.append(snap)
        return snap

    # ---------- sample ----------
    def sample_opponent(self, rng: random.Random = None) -> Optional[Snapshot]:
        """Weighted toward recent snapshots (exponential decay by recency
        rank), but every snapshot keeps nonzero probability so the policy
        doesn't just forget how to beat older strategies."""
        if not self.snapshots:
            return None
        rng = rng or random
        ordered = sorted(self.snapshots, key=lambda s: s.step)
        n = len(ordered)
        # rank 0 = oldest .. n-1 = newest; weight grows toward newest
        weights = [
            2 ** ((rank - (n - 1)) / self.recency_halflife_snapshots)
            for rank in range(n)
        ]
        total = sum(weights)
        r = rng.random() * total
        acc = 0.0
        for snap, w in zip(ordered, weights):
            acc += w
            if r <= acc:
                return snap
        return ordered[-1]

    def load_opponent_state_dict(self, snap: Snapshot, map_location="cpu"):
        return torch.load(snap.path, map_location=map_location, weights_only=True)

    # ---------- serialize round-trip through CheckpointManager ----------
    def to_meta(self) -> dict:
        return {
            "snapshots_dir": self.snapshots_dir,
            "recency_halflife_snapshots": self.recency_halflife_snapshots,
            "snapshots": [
                {"step": s.step, "lineage_id": s.lineage_id, "path": s.path,
                 "added_at": s.added_at}
                for s in self.snapshots
            ],
        }

    @classmethod
    def from_meta(cls, meta: dict) -> "OpponentPool":
        pool = cls(
            snapshots_dir=meta["snapshots_dir"],
            recency_halflife_snapshots=meta.get("recency_halflife_snapshots", 8.0),
        )
        for s in meta.get("snapshots", []):
            # Skip snapshots whose weight file no longer exists on disk
            # (e.g. manual cleanup) rather than crashing resume.
            if os.path.exists(s["path"]):
                pool.snapshots.append(Snapshot(**s))
        return pool

    def lineage_ids(self) -> list[str]:
        return sorted({s.lineage_id for s in self.snapshots})
