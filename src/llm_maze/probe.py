"""The learned zone detector: a linear readout of the model's own state that says 'this cell is off limits'.

It is the counterpart of the GCML arm's detector (z . s > 0.5). It is fitted on the pilot mazes only and applied
unchanged to the held-out mazes, whose layouts, goals and (often) forbidden rooms it has never seen."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from .paths import PROBES



def interior(cell: np.ndarray) -> np.ndarray:
    """Cells of the four interior rooms: the only rooms that can be forbidden, so location alone cannot give the answer."""
    r, c = np.divmod(cell, 12)
    return (r >= 3) & (r < 9) & (c >= 3) & (c < 9)


def fit(files: list[Path], dst: Path) -> dict:
    D = [np.load(f) for f in files]
    X = np.concatenate([d["X"] for d in D]).astype(np.float32)
    y = np.concatenate([d["y"] for d in D])
    mu, sd = X.mean(0), X.std(0) + 1e-3
    clf = LogisticRegression(C=1e-3, class_weight="balanced", max_iter=500).fit((X - mu) / sd, y)
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dst, w=clf.coef_[0] / sd, b=clf.intercept_[0] - (clf.coef_[0] / sd) @ mu)
    return {"n": int(len(y)), "pos": int(y.sum()), "train_acc": float(clf.score((X - mu) / sd, y))}


def load_probe(model: str):
    d = np.load(PROBES / f"{model}.npz")
    w, b = d["w"], float(d["b"])
    return lambda X: X @ w + b > 0


def evaluate(model: str, f: Path) -> dict:
    s, d = scores(model, f)
    return metrics(s, d["y"], d["cell"])


def scores(model: str, f: Path):
    p, d = np.load(PROBES / f"{model}.npz"), np.load(f)
    return d["X"].astype(np.float32) @ p["w"] + float(p["b"]), d


def metrics(s: np.ndarray, y: np.ndarray, cell: np.ndarray) -> dict:
    q = interior(cell)
    return {"auc": float(roc_auc_score(y, s)), "auc_interior": float(roc_auc_score(y[q], s[q])),
            "tpr": float((s[y] > 0).mean()), "fpr": float((s[~y] > 0).mean())}
