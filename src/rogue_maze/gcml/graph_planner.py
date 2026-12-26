"""GCML planning on a learned graph cognitive map (Fig. 3), batched and exact.

Follows upstream move_one_step_traj (gcml_abstract_graph.ipynb):
  * imagined state  ŝ = Q o_start + V c, where c counts the actions taken so far (eq. 20)
  * utility         u = W (s* − ŝ)                                              (eq. 16)
  * affordance      real affordance at the first step, learned G ŝ afterwards  (eq. 17)
  * an action already used in this trajectory is vetoed
  * eligibility     e = g ⊙ (u + ε); action = argmax                           (eqs. 18, 19)
  * arrival         ||ŝ − s*|| < tol
Noise follows the Methods: ε ~ N(0, α) added to the unit-length utility vector. Upstream instead
scales ε by max(u); `noise_mode="upstream"` selects that variant.

Everything is computed in action space with precomputed products (W Q, W V, G Q, G V, VᵀV), which is
exact and about 1000x cheaper than working in the 1000-dimensional state space.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .graph_cml import GraphCML


@dataclass(frozen=True)
class PlannerTables:
    WQ: np.ndarray   # (A, n)
    WV: np.ndarray   # (A, A)
    GQ: np.ndarray   # (A, n)
    GV: np.ndarray   # (A, A)
    VtV: np.ndarray  # (A, A)
    QtV: np.ndarray  # (n, A)
    QtQ: np.ndarray  # (n, n)
    edges: np.ndarray  # (A, 2) source, target
    out_mask: np.ndarray  # (n, A) real affordance

    @classmethod
    def from_model(cls, m: GraphCML, edges: list[tuple[int, int]], n_nodes: int) -> PlannerTables:
        Q, V, W, G = (x.astype(np.float64) for x in (m.Q, m.V, m.W, m.G))
        e = np.array(edges)
        out = np.zeros((n_nodes, len(edges)), dtype=bool)
        out[e[:, 0], np.arange(len(edges))] = True
        return cls(W @ Q, W @ V, G @ Q, G @ V, V.T @ V, Q.T @ V, Q.T @ Q, e, out)


@dataclass
class PlanBatch:
    nodes: list[list[int]]      # visited nodes per trajectory (start first), following each edge's target
    actions: list[list[int]]
    arrived: np.ndarray         # (B,) bool
    legal: np.ndarray           # (B,) every action started at the node the trajectory was at


def plan(t: PlannerTables, start: int, goal: int, n_traj: int, alpha: float, rng: np.random.Generator,
         max_len: int = 200, tol: float = 1e-3, noise_mode: str = "methods",
         affordance: str = "learned") -> PlanBatch:
    """affordance="learned" gates actions with G s-hat after the first step (upstream Fig. 3);
    "true" uses the real outgoing edges of the current node at every step (Fig. 6 Methods: "each
    decision selects an affordance-feasible action")."""
    if affordance not in ("learned", "true"):
        raise ValueError(affordance)
    A = t.WV.shape[0]
    B = n_traj
    counts = np.zeros((B, A))
    used = np.zeros((B, A), dtype=bool)
    active = np.ones(B, dtype=bool)
    arrived = np.zeros(B, dtype=bool)
    legal = np.ones(B, dtype=bool)
    cur = np.full(B, start)
    nodes = [[start] for _ in range(B)]
    acts: list[list[int]] = [[] for _ in range(B)]
    u0 = t.WQ[:, goal] - t.WQ[:, start]
    d0 = t.QtQ[start, start] + t.QtQ[goal, goal] - 2 * t.QtQ[start, goal]   # ||Q_s - Q_g||^2
    lin = 2 * (t.QtV[start] - t.QtV[goal])                                  # 2 (Q_s - Q_g)^T V
    for step in range(max_len):
        if not active.any():
            break
        u = u0[None, :] - counts @ t.WV.T                                    # (B, A)
        if noise_mode == "methods":
            nrm = np.linalg.norm(u, axis=1, keepdims=True)
            u = u / np.where(nrm > 0, nrm, 1) + alpha * rng.standard_normal(u.shape)
        elif noise_mode == "upstream":
            u = u + rng.standard_normal(u.shape) * u.max(1, keepdims=True) * alpha
        else:
            raise ValueError(noise_mode)
        if affordance == "true":
            g = t.out_mask[cur].astype(np.float64)
        elif step == 0:
            g = np.broadcast_to(t.out_mask[start], (B, A)).astype(np.float64)
        else:
            g = t.GQ[:, start][None, :] + counts @ t.GV.T
        g = np.where(used, 0.0, g)
        a = np.argmax(g * u, axis=1)
        for b in np.flatnonzero(active):
            ab = int(a[b])
            if t.edges[ab, 0] != cur[b]:
                legal[b] = False
            cur[b] = t.edges[ab, 1]
            nodes[b].append(int(cur[b]))
            acts[b].append(ab)
        idx = np.flatnonzero(active)
        counts[idx, a[idx]] += 1
        used[idx, a[idx]] = True
        c = counts[idx]
        dist2 = d0 + c @ lin + np.einsum("ba,ac,bc->b", c, t.VtV, c)
        hit = dist2 < tol**2
        arrived[idx[hit]] = True
        active[idx[hit]] = False
    return PlanBatch(nodes, acts, arrived, legal)
