"""Run the walk prompts through a model and keep one state vector per place (the 'code'), plus next-place predictions."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from rogue_maze.maze import generate

from . import prompts as P
from .config import LLMConfig
from .walks import make_walk, shuffled


def place_codes(H: np.ndarray, cells: np.ndarray, n: int, burn: int) -> np.ndarray:
    """(L, n, d) mean state per cell over visits after the burn-in; NaN where a cell was not visited again."""
    late = np.arange(len(cells)) >= burn
    X = H - H.mean(1, keepdims=True)
    C = np.full((H.shape[0], n, H.shape[2]), np.nan, np.float32)
    for i in range(n):
        q = late & (cells == i)
        if q.any():
            C[:, i] = X[:, q].mean(1)
    return C


def recent_words(E0: np.ndarray, decay: float = 0.7) -> np.ndarray:
    """Control code: a fading average of the raw word embeddings up to each token. No model computation at all."""
    out, a = np.empty_like(E0), np.zeros(E0.shape[1], np.float32)
    for t in range(len(E0)):
        a = decay * a + E0[t]
        out[t] = a
    return out


def step_kinds(cells: np.ndarray, acts: np.ndarray) -> np.ndarray:
    """What the walk had already shown before each step t -> t+1:
    0 this exact move, 1 only the reverse move, 2 neither, but the destination was visited, 3 a new destination."""
    seen, been, out = set(), {int(cells[0])}, []
    for i, j in zip(cells[:-1], cells[1:]):
        i, j = int(i), int(j)
        out.append(0 if (i, j) in seen else 1 if (j, i) in seen else 2 if j in been else 3)
        seen.add((i, j))
        been.add(j)
    return np.array(out)


def clone_decode(H: np.ndarray, cells: np.ndarray, name: np.ndarray, burn: int, min_visits: int = 3) -> list[float]:
    """Leave-one-visit-out nearest-centroid decoding of WHICH of two places sharing a name the walk is at. Chance 0.5."""
    late = np.flatnonzero(np.arange(len(cells)) >= burn)
    acc = []
    for l in range(H.shape[0]):
        hit = []
        for nm in np.unique(name[cells]):
            v = late[name[cells[late]] == nm]
            a, b = [v[cells[v] == c] for c in np.flatnonzero(name == nm)]
            if min(len(a), len(b)) < min_visits:
                continue
            A, B = H[l, a], H[l, b]
            for X, Y in ((A, B), (B, A)):
                cx = (X.sum(0) - X) / (len(X) - 1)
                hit.append(np.mean(((X - cx) ** 2).sum(1) < ((X - Y.mean(0)) ** 2).sum(1)))
        acc.append(float(np.mean(hit)))
    return acc


def clone_predict(lp: np.ndarray, cells: np.ndarray, acts: np.ndarray, name: np.ndarray, m, burn: int) -> tuple[int, int]:
    """Steps whose next name depends on WHICH clone we are at (both clones have this move, to differently named places,
    both already walked). Counts how often the model prefers the right name. A memory of name + move alone gets 0.5."""
    nb = [dict(P.moves(m, i)) for i in range(m.n)]
    seen, k, n = set(), 0, 0
    for t in range(len(acts)):
        i, a, j = int(cells[t]), int(acts[t]), int(cells[t + 1])
        tw = [c for c in np.flatnonzero(name == name[i]) if c != i][0]
        if t >= burn and (i, a) in seen and (tw, a) in seen and name[nb[tw][a]] != name[j]:
            n += 1
            k += lp[t, name[j]] > lp[t, name[nb[tw][a]]]
        seen.add((i, a))
    return int(k), int(n)


def record_maze(e, cfg: LLMConfig, mid: int, names: list[str], out: Path) -> dict:
    m = generate(cfg.maze, mid)
    layers = cfg.layers(e.name)
    vocab = [" " + x for x in names]
    T, burn = cfg.walk_len, cfg.burn_in
    pos = np.arange(2 * T - 1)
    codes, rec, name_of, pred = [], [], [], []

    def read(w):
        H, lp = e.read(w.text(names, P.DIRS), pos, layers, vocab)
        assert np.isfinite(H).all()
        return H[:, ::2], recent_words(H[0])[None, ::2], lp[::2][:T - 1]

    for r in range(cfg.remaps):
        w = make_walk(m, T, r, cfg.maze.seed_base)
        H, R, lp = read(w)
        codes.append(place_codes(H, w.cells, m.n, burn))
        rec.append(place_codes(R, w.cells, m.n, burn)[0])
        name_of.append(w.name_of)
        tgt = w.name_of[w.cells[1:]]
        kinds = step_kinds(w.cells, w.acts)
        hit = lp.argmax(1) == tgt
        pt = np.exp(lp[np.arange(T - 1), tgt])
        pred.append({"kinds": kinds.tolist(), "hit": hit.astype(int).tolist(), "p": np.round(pt, 3).tolist()})
    w0 = make_walk(m, T, 0, cfg.maze.seed_base)
    sh = shuffled(w0, mid)
    H, _, lps = read(sh)
    shuf = place_codes(H, sh.cells, m.n, burn)           # shuffled text, its own labels
    drift = place_codes(H, w0.cells, m.n, burn)          # shuffled text, labels of the real walk: only slow drift can score
    wa = make_walk(m, T, 0, cfg.maze.seed_base, aliased=True)
    H, R, lpa = read(wa)
    clone = {"decode": clone_decode(H, wa.cells, wa.name_of, burn), "decode_recent": clone_decode(R, wa.cells, wa.name_of, burn)[0],
             "predict": clone_predict(lpa, wa.cells, wa.acts, wa.name_of, m, burn)}
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"codes_m{mid}.npz", codes=np.stack(codes).astype(np.float16), recent=np.stack(rec).astype(np.float16),
             name_of=np.stack(name_of), shuf=shuf.astype(np.float16), drift=drift.astype(np.float16), layers=layers)
    return {"mid": mid, "pred": pred, "clone": clone, "shuf_hit": float((lps.argmax(1) == sh.name_of[sh.cells[1:]]).mean())}
