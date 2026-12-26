"""Small stand-ins for the bulky recordings, so that map tests and the transplant can be checked without the models.

The recorded activity is about 800 MB. Every test and the planner use only inner products between places, so for the
main layer the 144 x 144 table of inner products carries the same information. reference/compact holds those tables,
the 30 main axes that the planner received, and the detector's scores.   python -m llm_maze.compact exploratory|confirmatory   writes them from a finished run."""

from __future__ import annotations

import json
import sys

import numpy as np

from .config import CONFIRMATORY, EXPLORATORY, MODELS, LLMConfig
from .maptests import pca
from .paths import REFERENCE, run_dir
from .probe import scores

FOLDER = REFERENCE / "compact"
IU = np.triu_indices(144)


def pack(C: np.ndarray) -> np.ndarray:
    """Upper triangle of the inner products of centred place codes; places never visited stay NaN."""
    ok = np.isfinite(C).all(1)
    X = np.where(ok[:, None], C - C[ok].mean(0), 0.0).astype(np.float64)
    G = X @ X.T
    G[~ok] = G[:, ~ok] = np.nan
    return G[IU].astype(np.float32)


def unpack(g: np.ndarray) -> np.ndarray:
    """A code with these inner products (one row per place)."""
    G = np.zeros((144, 144))
    G[IU] = g
    G = np.triu(G) + np.triu(G, 1).T
    ok = np.isfinite(np.diag(G))
    w, U = np.linalg.eigh(np.where(ok[:, None] & ok[None], np.nan_to_num(G), 0.0))
    return np.where(ok[:, None], U * np.sqrt(np.maximum(w, 0)), np.nan)


def write(cfg: LLMConfig) -> None:
    from .analyze import load, maps_for_model
    out = {}
    for m in MODELS:
        d = maps_for_model(cfg, m, load(cfg, m, "record"))
        out[f"{m}|avg"] = np.stack([pack(d["avg_code"][i]) for i in cfg.maze_ids])
        out[f"{m}|rec"] = np.stack([pack(d["rec_code"][i]) for i in cfg.maze_ids])
        for k in ("avg", "rec"):
            out[f"{m}|{k}|pca"] = np.stack([pca(d[f"{k}_code"][i], 30) for i in cfg.maze_ids])
        for i in cfg.maze_ids:
            s, p = scores(m, run_dir(cfg, m) / f"probe_m{i}.npz")
            out |= {f"{m}|probe{i}|s": s, f"{m}|probe{i}|y": p["y"], f"{m}|probe{i}|cell": p["cell"]}
        print(cfg.split, m, flush=True)
    FOLDER.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FOLDER / f"{cfg.split}.npz", mazes=np.array(cfg.maze_ids), **out)


if __name__ == "__main__":
    write({"exploratory": EXPLORATORY, "confirmatory": CONFIRMATORY}[sys.argv[1]])
