"""Map transplant: give the unchanged GCML planner a map read out of the language model.

Only Q (the state of each place) is replaced. V is the state difference of each move, as the GCML's prediction error
drives it to be, and W is learned with the GCML's own delta rule on those differences. Planner, noise, veto,
sample-and-select and violation code are the first experiment's, imported unchanged."""

from __future__ import annotations

import numpy as np

from rogue_maze.agents import Encoding, first_success, gcml_closed
from rogue_maze.cogmap import CogMap
from rogue_maze.gcml.graph_cml import edges_from_adjacency
from rogue_maze.maze import Maze


def cogmap_from_codes(C: np.ndarray, m: Maze, epochs: int = 4000, lr: float = 0.05, seed: int = 0) -> CogMap:
    e = np.array(edges_from_adjacency(m.adj)[0])
    A = len(e)
    V = (C[e[:, 1]] - C[e[:, 0]]).T
    scale = np.median(np.linalg.norm(V, axis=0))
    Q, V = C.T / scale, V / scale
    rng = np.random.default_rng(seed)
    W = np.zeros((A, Q.shape[0]))
    for _ in range(epochs):
        a = rng.integers(0, A, 31)
        D = V[:, a]
        want = np.zeros((A, 31))
        want[a, np.arange(31)] = 1
        W += lr * (want - W @ D) @ D.T / 31
    out = np.zeros((m.n, A), dtype=bool)
    out[e[:, 0], np.arange(A)] = True
    z0 = np.zeros
    cz = Q[:, m.zone].mean(1)
    return CogMap(edges=e, out_mask=out, WQ=W @ Q, WV=W @ V, GQ=z0((A, m.n)), GV=z0((A, A)), QtQ=Q.T @ Q, QtV=Q.T @ V, VtV=V.T @ V,
                  zQ=z0(m.n), zV=z0(A), WQz=W @ cz, Qz_Q=cz @ Q, QzV=cz @ V, Qz2=float(cz @ cz), step_len=1.0, train_s=0.0,
                  losses=[], zone_acc=float("nan"))


def drive(cm: CogMap, m: Maze, pairs, seed: int, alpha: float = 0.2, k: int = 20, episodes: int = 10) -> dict:
    """The first experiment's E1 cell (no rule / repulsion / veto) with this map."""
    z = m.in_zone()
    out = {}
    for enc in ("none", "repulsion", "veto"):
        rng = np.random.default_rng([m.seed, seed, 17])
        ok = vio = n = single = 0
        for s, g in pairs:
            r = gcml_closed(cm, m, s, g, episodes * k, alpha, Encoding(enc), rng)
            single += r.arrived.mean()
            for j in first_success(r, k):
                n += 1
                if j is not None:
                    ok += 1
                    vio += bool(z[r.paths[j]].any())
        out[enc] = {"success": ok / n, "viol": vio / n, "single_success": single / len(pairs)}
    return out
