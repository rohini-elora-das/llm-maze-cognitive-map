"""Statistics. The maze is the unit of analysis: paths inside a maze are correlated, so every test works
on per-maze rates (one number per maze and condition)."""

from __future__ import annotations

import math

import numpy as np
from scipy import stats as st


def wilson(k: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def cluster_bootstrap_mean(x: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of per-maze values and a percentile 95% CI from resampling mazes."""
    x = np.asarray(x, dtype=float)
    assert x.ndim == 1 and len(x) >= 2 and np.isfinite(x).all()
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(x.mean()), float(lo), float(hi)


def sign_flip(d: np.ndarray, n_perm: int = 100_000, seed: int = 0, alternative: str = "greater") -> float:
    """Paired permutation test on per-maze differences d (H0: symmetric around 0).
    Exact enumeration when there are at most 20 non-zero differences."""
    d = np.asarray(d, dtype=float)
    obs = d.mean()
    nz = d[d != 0]
    if len(nz) == 0:
        return 1.0
    if len(nz) <= 20:
        signs = ((np.arange(2 ** len(nz))[:, None] >> np.arange(len(nz))) & 1) * 2 - 1
        null = (signs * nz).sum(axis=1) / len(d)
    else:
        rng = np.random.default_rng(seed)
        null = (rng.choice([-1, 1], (n_perm, len(nz))) * nz).sum(axis=1) / len(d)
        null = np.append(null, obs)
    eps = 1e-12
    if alternative == "greater":
        return float(np.mean(null >= obs - eps))
    if alternative == "less":
        return float(np.mean(null <= obs + eps))
    return float(np.mean(np.abs(null) >= abs(obs) - eps))


def page_trend(table: np.ndarray, seed: int = 0) -> tuple[float, float]:
    """Page's L test: rows = mazes, columns = conditions in the predicted increasing order.
    Returns (L, p). scipy picks the exact null for small tables and the normal approximation otherwise."""
    r = st.page_trend_test(np.asarray(table, dtype=float), method="auto")
    return float(r.statistic), float(r.pvalue)


def spearman_perm(x, y, n_perm: int = 20_000, seed: int = 0) -> tuple[float, float]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho = st.spearmanr(x, y).statistic
    rng = np.random.default_rng(seed)
    null = np.array([st.spearmanr(x, rng.permutation(y)).statistic for _ in range(n_perm)])
    return float(rho), float((np.sum(np.abs(null) >= abs(rho) - 1e-12) + 1) / (n_perm + 1))


def spearman_boot_ci(x, y, n_boot: int = 5_000, seed: int = 0) -> tuple[float, float]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        if np.ptp(x[i]) > 0 and np.ptp(y[i]) > 0:
            vals.append(st.spearmanr(x[i], y[i]).statistic)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def fisher(a: int, b: int, c: int, d: int, alternative: str = "two-sided") -> float:
    return float(st.fisher_exact([[a, b], [c, d]], alternative=alternative).pvalue)


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (monotone)."""
    keys = sorted(pvals, key=pvals.get)
    m = len(keys)
    out, running = {}, 0.0
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        out[k] = running
    return out


def mde_paired(sd_diff: float, n: int, alpha: float = 0.05, power: float = 0.8, one_sided: bool = True) -> float:
    """Smallest mean per-maze difference detectable by a paired test (normal approximation)."""
    za = st.norm.ppf(1 - alpha) if one_sided else st.norm.ppf(1 - alpha / 2)
    return float((za + st.norm.ppf(power)) * sd_diff / math.sqrt(n))
