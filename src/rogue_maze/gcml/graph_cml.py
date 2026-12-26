"""CML on an abstract graph (Fig. 3), NumPy port of upstream gcml_abstract_graph.ipynb.

All learning is local and gradient-free, exactly as upstream (which ran under
torch.no_grad()). Fancy-index updates with repeated indices keep the last write,
matching torch's index_put semantics used upstream.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def edges_from_adjacency(adj: np.ndarray) -> tuple[list[tuple[int, int]], dict[tuple[int, int], int]]:
    n = adj.shape[0]
    edges: list[tuple[int, int]] = []
    idx: dict[tuple[int, int], int] = {}
    for i in range(n):
        for j in range(i + 1, n):
            if adj[i, j] != 0:
                for e in ((i, j), (j, i)):
                    idx[e] = len(edges)
                    edges.append(e)
    return edges, idx


def random_walks(adj: np.ndarray, n_traj: int, length: int, rng: np.random.Generator,
                 action_idx: dict[tuple[int, int], int]) -> np.ndarray:
    """(n_traj, length-1, 3) array of (node, action, next_node)."""
    n = adj.shape[0]
    nbrs = [np.flatnonzero(adj[i]) for i in range(n)]
    out = np.empty((n_traj, length - 1, 3), dtype=np.int64)
    for k in range(n_traj):
        cur = int(rng.integers(n))
        for t in range(length - 1):
            nxt = int(nbrs[cur][rng.integers(len(nbrs[cur]))])
            out[k, t] = (cur, action_idx[(cur, nxt)], nxt)
            cur = nxt
    return out


@dataclass
class GraphCML:
    o_size: int
    a_size: int
    s_dim: int
    rng: np.random.Generator
    Q: np.ndarray = field(init=False)
    V: np.ndarray = field(init=False)
    W: np.ndarray = field(init=False)
    G: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        r = self.rng
        self.Q = r.standard_normal((self.s_dim, self.o_size)).astype(np.float32)
        self.V = (0.1 * r.standard_normal((self.s_dim, self.a_size))).astype(np.float32)
        self.W = (0.1 * r.standard_normal((self.a_size, self.s_dim))).astype(np.float32)
        self.G = (0.1 * r.standard_normal((self.a_size, self.s_dim))).astype(np.float32)

    def train_step(self, o_pre: np.ndarray, action: np.ndarray, o_next: np.ndarray,
                   affordance: np.ndarray) -> tuple[float, float, float]:
        """One local-plasticity update on a batch of transitions. Returns the three MSE losses.

        affordance: (o_size, a_size) binary matrix of available actions per node.
        """
        b = o_pre.shape[0]
        desired = np.eye(self.a_size, dtype=np.float32)[action].T
        s_pre = self.Q[:, o_pre]
        s_next = self.Q[:, o_next]
        s_predict = s_pre + self.V[:, action]
        utility = self.W @ (s_next - s_pre)
        aff_pred = self.G @ s_next
        pred_err = s_next - s_predict
        state_diff = s_next - s_pre

        self.Q[:, o_next] += -0.1 * pred_err
        self.V[:, action] += 0.01 * pred_err
        self.W += 0.01 * (desired - utility) @ state_diff.T / b
        desired_aff = affordance[o_pre].T.astype(np.float32)
        self.G += 0.0005 * (desired_aff - aff_pred) @ s_pre.T / b

        losses = (float(np.mean(pred_err**2)), float(np.mean((desired - utility) ** 2)),
                  float(np.mean((desired_aff - aff_pred) ** 2)))
        assert all(np.isfinite(losses)), f"non-finite loss {losses}"
        return losses
