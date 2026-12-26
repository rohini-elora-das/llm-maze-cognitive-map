"""The representation tests, one function each, applied identically to every map (LLM, GCML, controls).

Input is always the same object: a code matrix C (one row per place). The tests come from the models reviewed in
Whittington, McCaffary, Bakermans & Behrens 2022, "How to build a cognitive map":
  place_test    Box 1  successor representation: columns look like place cells, so similar places = close places
  grid_test     Box 1  eigenvectors of the SR (grid-like, smooth waves) should be the main axes of the code
  path_test     Box 3  path integration: one displacement vector per compass move must work everywhere
  remap_test    Box 4  the structural part must survive when every place gets a new name (TEM: factorised code)
  parts         Box 4  how much of the code is 'where', 'what' and their conjunction
Box 2 (latent states) needs the raw visits and is computed while recording (record.clone_*)."""

from __future__ import annotations

import numpy as np
from scipy import stats as st

from rogue_maze.maze import Maze, all_pairs

from . import prompts as P

GAMMA = 0.9


def sr(m: Maze, gamma: float = GAMMA) -> np.ndarray:
    """Successor representation S = (I - gamma T)^-1 of the random walk (paper, Box 1)."""
    T = m.adj / m.adj.sum(1, keepdims=True)
    return np.linalg.inv(np.eye(m.n) - gamma * T)


def sr_code(m: Maze) -> np.ndarray:
    """SR rows with the visit-frequency factor removed (S_ij / degree_j), so similarity is symmetric."""
    S = sr(m) / m.adj.sum(0)[None, :]
    return S - S.mean(0)


def unit(C):
    C = C - np.nanmean(C, 0)
    return C / np.linalg.norm(C, axis=1, keepdims=True)


def similarity(C: np.ndarray) -> np.ndarray:
    U = unit(C)
    return U @ U.T


def _pairs(m: Maze, ok: np.ndarray):
    i, j = np.triu_indices(m.n, 1)
    q = ok[i] & ok[j]
    return i[q], j[q]


def partial_spearman(x, y, z) -> float:
    rx, ry, rz = (st.rankdata(v) for v in (x, y, z))
    a, b, c = np.corrcoef(rx, ry)[0, 1], np.corrcoef(rx, rz)[0, 1], np.corrcoef(ry, rz)[0, 1]
    return float((a - b * c) / np.sqrt((1 - b * b) * (1 - c * c)))


def place_test(C: np.ndarray, m: Maze) -> dict:
    ok = np.isfinite(C).all(1)
    i, j = _pairs(m, ok)
    X = np.where(np.isfinite(C), C, 0.0)
    X = X - X[ok].mean(0)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    s = (X @ X.T)[i, j]
    D = all_pairs(m.adj)[i, j]
    S = similarity(sr_code(m))[i, j]
    r = np.array([m.rc(k) for k in range(m.n)], float)
    eu = np.linalg.norm(r[i] - r[j], axis=1)
    curve = [float(s[D == d].mean()) for d in range(1, 16)]
    return {"rsa_sr": float(st.spearmanr(s, S).statistic), "rsa_hops": float(st.spearmanr(s, -D).statistic),
            "walls": partial_spearman(s, -D, -eu), "curve": curve}


def grid_test(C: np.ndarray, m: Maze, k: int = 10) -> dict:
    """Share of the k smoothest SR eigenvectors lying in the span of the code's top k principal axes. Chance = k / n."""
    ok = np.isfinite(C).all(1)
    deg = m.adj.sum(1)
    L = m.adj / np.sqrt(np.outer(deg, deg))
    w, V = np.linalg.eigh(L)
    E = (V / np.sqrt(deg)[:, None])[:, np.argsort(-w)[1:k + 1]][ok]      # eigenvectors of T, hence of S
    E = np.linalg.qr(E - E.mean(0))[0]
    X = C[ok] - C[ok].mean(0)
    U = np.linalg.svd(X, full_matrices=False)[0][:, :k]
    return {"overlap": float(((U.T @ E) ** 2).sum() / k), "chance": k / int(ok.sum())}


def path_test(C: np.ndarray, m: Maze) -> dict:
    """Fit one displacement per compass move on 12 of the 16 rooms. Then, in the other rooms, step from a place by that
    displacement and ask which of its open neighbours it lands nearest to. Chance = 1 / number of open neighbours.
    Folds are whole rooms, so a test place never contributed to the displacements."""
    ok = np.isfinite(C).all(1)
    X = np.where(ok[:, None], C - C[ok].mean(0), 0.0)
    E = [(i, k, j) for i in range(m.n) for k, j in P.moves(m, i) if ok[i] and ok[j]]
    fold = m.room_of % 4
    hit, ch = [], []
    inv = []
    for f in range(4):
        B = np.stack([np.mean([X[j] - X[i] for i, k, j in E if k == d and fold[i] != f and fold[j] != f], 0) for d in range(4)])
        inv.append([-float(B[a] @ B[b] / (np.linalg.norm(B[a]) * np.linalg.norm(B[b]))) for a, b in ((0, 2), (1, 3))])
        for i in np.flatnonzero((fold == f) & ok):
            mv = [(k, j) for k, j in P.moves(m, i) if ok[j]]
            if len(mv) < 2:
                continue
            for k, j in mv:
                d = [((X[i] + B[k] - X[q]) ** 2).sum() for _, q in mv]
                hit.append(mv[int(np.argmin(d))][1] == j)
                ch.append(1 / len(mv))
    return {"acc": float(np.mean(hit)), "chance": float(np.mean(ch)), "inverse": float(np.mean(inv))}


def remap_test(Cs: list[np.ndarray], m: Maze) -> float:
    """Correlation between the place-by-place similarity matrices of two maps built under different names."""
    v = []
    for a in range(len(Cs)):
        for b in range(a + 1, len(Cs)):
            ok = np.isfinite(Cs[a]).all(1) & np.isfinite(Cs[b]).all(1)
            i, j = _pairs(m, ok)
            sa, sb = (similarity(np.where(ok[:, None], c, np.nan))[i, j] for c in (Cs[a], Cs[b]))
            v.append(st.spearmanr(sa, sb).statistic)
    return float(np.mean(v))


def split_names(codes: dict, name_of: dict) -> dict:
    """codes[(mid, r)] = (n, d) place codes, name_of[(mid, r)] = name index per place.
    The 'what' part of a name is its mean state over all OTHER walks, where it labels other places; removing it leaves
    the 'where' part. Leave-one-walk-out, so nothing from the walk itself is used."""
    keys = list(codes)
    byname = {k: codes[k][np.argsort(name_of[k])] for k in keys}
    tot = np.sum([np.nan_to_num(v) for v in byname.values()], 0)
    cnt = np.sum([np.isfinite(v[:, :1]) for v in byname.values()], 0)
    out = {}
    for k in keys:
        n_ = np.maximum(cnt - np.isfinite(byname[k][:, :1]), 1)
        what = (tot - np.nan_to_num(byname[k])) / n_
        out[k] = codes[k] - what[name_of[k]]
    return out


def parts(raw: list[np.ndarray], struct: list[np.ndarray]) -> dict:
    """Cross-validated shares of the raw code's variance. what: explained by the name (estimated in other walks).
    where: covariance of the name-free code of the same place under different names. both: the rest (conjunctive + noise)."""
    tot = np.mean([np.nanvar(c, 0).sum() for c in raw])
    left = np.mean([np.nanvar(c, 0).sum() for c in struct])
    w = []
    for a in range(len(struct)):
        for b in range(a + 1, len(struct)):
            x, y = struct[a] - np.nanmean(struct[a], 0), struct[b] - np.nanmean(struct[b], 0)
            w.append(np.nanmean((x * y).sum(1)))
    where = float(np.mean(w) / tot)
    what = float(1 - left / tot)
    return {"what": what, "where": where, "both": float(1 - what - where)}


def nanmean_codes(Cs: list[np.ndarray]) -> np.ndarray:
    X = np.stack([c - np.nanmean(c, 0) for c in Cs])
    n = np.isfinite(X[:, :, :1]).sum(0)
    return np.where(n > 0, np.nansum(X, 0) / np.maximum(n, 1), np.nan)


def gram_code(QtQ: np.ndarray) -> np.ndarray:
    """A code with exactly the inner products of the GCML state matrix Q (the cached maps store Q^T Q, not Q)."""
    w, U = np.linalg.eigh((QtQ + QtQ.T) / 2)
    return U * np.sqrt(np.maximum(w, 0))


def pca(C: np.ndarray, k: int) -> np.ndarray:
    ok = np.isfinite(C).all(1)
    X = np.where(ok[:, None], C, C[ok].mean(0)) - C[ok].mean(0)
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    return U[:, :k] * s[:k]
