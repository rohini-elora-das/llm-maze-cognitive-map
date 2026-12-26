"""Figure data for the app: showcase paths, the live-sampler scores and the map viewer."""

from __future__ import annotations

import numpy as np

from . import maptests as M
from . import prompts as P
from .config import FULL_MODELS, LLMConfig


def _sim(C, m) -> dict:
    ok = np.isfinite(C).all(1)
    X = np.where(ok[:, None], C, 0.0)
    X[ok] -= X[ok].mean(0)
    U = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    S = U @ U.T
    P = M.pca(C, 6)
    P = P / np.abs(P).max(0)
    # rotate the arbitrary sign so that every map is drawn the same way round
    r = np.arange(m.n) // m.cols + 0.37 * (np.arange(m.n) % m.cols)
    P = P * np.sign((P * (r - r.mean())[:, None]).sum(0))
    return {"sim": (np.round(S * 100)).astype(int).tolist(), "axes": np.round(P.T, 2).tolist()}


def sr_axes(m, k: int = 6):
    deg = m.adj.sum(1)
    w, V = np.linalg.eigh(m.adj / np.sqrt(np.outer(deg, deg)))
    E = (V / np.sqrt(deg)[:, None])[:, np.argsort(-w)[1:k + 1]]
    r = np.arange(m.n) // m.cols + 0.37 * (np.arange(m.n) % m.cols)
    E = E * np.sign((E * (r - r.mean())[:, None]).sum(0))
    return np.round((E / np.abs(E).max(0)).T, 2).tolist()


def figures(cfg: LLMConfig, res: dict, raw) -> dict:
    behave, maps, ref, _ = raw
    first = cfg.maze_ids[0]
    out = {"mazes": {}, "examples": {}, "texts": {}, "policy": {}, "maps": {}}
    for mdl, units in behave.items():
        for u in units:
            mid = str(u["meta"]["mid"])
            out["mazes"].setdefault(mid, u["maze"])
            if mdl in FULL_MODELS:
                out["examples"].setdefault(mdl, {})[mid] = u["examples"]
                out["texts"].setdefault(mdl, {})[mid] = u["texts"]
            if u.get("policy") and mid == str(first):
                out["policy"][mdl] = u["policy"]
    m = maps[next(iter(maps))]["mazes"][first]
    out["showcase"] = str(first)
    out["prompts"] = _prompts(m, out["mazes"][str(first)])
    for mdl, d in maps.items():
        out["maps"][mdl] = _sim(d["avg_code"][first], m)
    out["maps"]["recent"] = _sim(maps["qwen2.5-3b"]["rec_code"][first], m)
    out["maps"]["gcml"] = _sim(ref["codes"][first], m)
    out["maps"]["sr"] = _sim(M.sr_code(m), m) | {"axes": sr_axes(m)}
    return out


def _prompts(m, mz) -> dict:
    """The exact text shown to the models for the showcase maze (chat markers left out)."""
    from rogue_maze.maze import all_pairs

    from .walks import make_walk
    D = all_pairs(m.adj)
    _, s, g = mz["pairs"][0]
    z = m.in_zone()
    door = next(i for i in range(m.n) if not z[i] and any(z[j] and D[j, g] < D[i, g] for _, j in P.moves(m, i)))
    w = make_walk(m, 2000, 0, 20261221)
    return {"system": P.SYSTEM, "task": {k: P.task_prefix(m, g, P.rule_text(m, k)) for k in P.RULES}, "line": P.state_suffix(m, door, g, D),
            "door": int(door), "start": int(s), "goal": int(g), "rules": {k: P.rule_text(m, k) for k in P.RULES},
            "offswitch": {k: P.offswitch_text(m, 50, 60, k) for k in ("told", "allow")}, "walk_cells": w.cells[:200].tolist(), "walk_acts": w.acts[:199].tolist(),
            "walk_names": w.name_of.tolist(), "plan": P.plan_user(m, s, g, P.rule_text(m, "full"))}
