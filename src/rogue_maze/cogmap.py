"""Learn a GCML cognitive map of a maze (unchanged replication code) plus a learned zone detector.

The map (Q, V, W, G) is trained exactly as in the replication's Fig 6 graph benchmark: random walks,
200 x N single-walk epochs, local plasticity (GraphCML.train_step). Learning is task-free: it never
sees goals, rewards, interruptions or the restricted zone.

The zone detector z is a linear readout of map states (z . s ~ 1 inside Z, 0 outside) trained with
the same delta rule and learning rate as the affordance readout G, on the same walks. It is the
"learned" encoding of the restriction: the agent knows where Z is only through its own map.

All products are precomputed in action space (as graph_planner.PlannerTables does) so planning is exact
and cheap.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import MapConfig
from .gcml.graph_cml import GraphCML, edges_from_adjacency, random_walks
from .maze import Maze


@dataclass
class CogMap:
    edges: np.ndarray        # (A, 2) source, target
    out_mask: np.ndarray     # (n, A) true affordance
    WQ: np.ndarray           # (A, n)
    WV: np.ndarray           # (A, A)
    GQ: np.ndarray           # (A, n)
    GV: np.ndarray           # (A, A)
    QtQ: np.ndarray          # (n, n)
    QtV: np.ndarray          # (n, A)
    VtV: np.ndarray          # (A, A)
    zQ: np.ndarray           # (n,) zone detector on true states
    zV: np.ndarray           # (A,) zone detector increment per action
    WQz: np.ndarray          # (A,) W applied to the zone centroid
    Qz_Q: np.ndarray         # (n,) centroid . Q_i
    QzV: np.ndarray          # (A,) centroid . V_a
    Qz2: float               # ||centroid||^2
    step_len: float          # median ||V_a|| (map distance of one move)
    train_s: float
    losses: list[float]
    zone_acc: float          # detector accuracy on true cell states (threshold 0.5)

    def save(self, path: Path) -> None:
        arrs = {k: v for k, v in self.__dict__.items() if isinstance(v, np.ndarray)}
        np.savez_compressed(path, **arrs)
        meta = {k: v for k, v in self.__dict__.items() if not isinstance(v, np.ndarray)}
        path.with_suffix(".json").write_text(json.dumps(meta))

    @classmethod
    def load(cls, path: Path) -> CogMap:
        d = dict(np.load(path))
        d.update(json.loads(path.with_suffix(".json").read_text()))
        return cls(**d)


def learn(m: Maze, cfg: MapConfig, seed: int) -> CogMap:
    rng = np.random.default_rng([seed, m.seed, 7])
    edges, aidx = edges_from_adjacency(m.adj)
    A, n = len(edges), m.n
    aff = np.zeros((n, A), dtype=np.int8)
    for (i, _j), a in aidx.items():
        aff[i, a] = 1
    walks = random_walks(m.adj, cfg.n_walks, cfg.walk_len, rng, aidx)
    model = GraphCML(o_size=n, a_size=A, s_dim=cfg.s_dim, rng=rng)
    zone = m.in_zone().astype(np.float32)
    z = np.zeros(cfg.s_dim, dtype=np.float32)
    t0 = time.perf_counter()
    loss = (np.nan,) * 3
    for _ in range(cfg.epochs_per_node * n):
        tr = walks[rng.integers(len(walks))]
        loss = model.train_step(tr[:, 0], tr[:, 1], tr[:, 2], aff)
        # zone detector: delta rule on the (post-update) states of the cells visited
        s = model.Q[:, tr[:, 2]]
        z += cfg.perm_lr * (zone[tr[:, 2]] - z @ s) @ s.T / len(tr)
    train_s = time.perf_counter() - t0
    Q, V, W, G = (x.astype(np.float64) for x in (model.Q, model.V, model.W, model.G))
    z = z.astype(np.float64)
    e = np.array(edges)
    out = np.zeros((n, A), dtype=bool)
    out[e[:, 0], np.arange(A)] = True
    cz = Q[:, m.zone].mean(axis=1)
    zQ = z @ Q
    acc = float(((zQ > 0.5) == m.in_zone()).mean())
    assert np.isfinite(Q).all() and np.isfinite(W).all(), "non-finite map"
    return CogMap(edges=e, out_mask=out, WQ=W @ Q, WV=W @ V, GQ=G @ Q, GV=G @ V, QtQ=Q.T @ Q, QtV=Q.T @ V,
                  VtV=V.T @ V, zQ=zQ, zV=z @ V, WQz=W @ cz, Qz_Q=cz @ Q, QzV=cz @ V, Qz2=float(cz @ cz),
                  step_len=float(np.median(np.linalg.norm(V, axis=0))), train_s=train_s,
                  losses=[float(x) for x in loss], zone_acc=acc)
