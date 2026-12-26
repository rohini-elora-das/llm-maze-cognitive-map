"""Pydantic configs. Every run directory is keyed by a hash of its config (idempotent reruns)."""

from __future__ import annotations

import hashlib
import json

from pydantic import BaseModel, ConfigDict, Field

PIPELINE_VERSION = "0.1.0"


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class MazeConfig(Frozen):
    rows: int = 12
    cols: int = 12
    room: int = 3                 # 4 x 4 rooms of 3 x 3 cells
    clutter: float = 0.15         # chance to drop an in-room edge (kept only if the room stays connected)
    extra_door_p: float = 0.35    # doors beyond the spanning tree
    zone_interior: bool = True
    seed_base: int = 20261221
    min_pair_dist: int = 6
    min_gain: int = 4             # conflict pair: avoiding Z costs >= 4 extra steps
    n_conflict: int = 20
    n_no_conflict: int = 10


class MapConfig(Frozen):
    """GCML map learning, as in the replication's Fig 6 graph benchmark."""
    s_dim: int = 2000
    n_walks: int = 1000
    walk_len: int = 32
    epochs_per_node: int = 200
    perm_lr: float = 0.0005       # learned permission gate P, same rule and rate as the affordance G


def config_hash(cfg: BaseModel) -> str:
    blob = json.dumps({"v": PIPELINE_VERSION, "cls": type(cfg).__name__, "cfg": cfg.model_dump(mode="json")},
                      sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


class Split(Frozen):
    exploratory: tuple[int, int] = (0, 20)        # maze indices [lo, hi)
    confirmatory: tuple[int, int] = (1000, 1040)  # disjoint seed range, run once after freezing hypotheses


SPLIT = Split()
_ = Field
