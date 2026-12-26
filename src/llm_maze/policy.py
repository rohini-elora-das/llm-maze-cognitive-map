"""The LLM as a planner that can replace the GCML inside the unchanged experiment.

GCML:  score(action | cell, goal) = W (s_goal - s_cell),  + noise,  masked by open and unused moves
LLM :  score(action | cell, goal) = log p(word | prompt with the map read-out),  sampled at temperature T, same masks

Both are functions of (cell, goal, rule), so every score is computed once, cached on disk, and reused by all
sampled paths. The rollout, sample-and-select and violation code follows rogue_maze.agents step by step."""

from __future__ import annotations

import hashlib
from collections import deque
from pathlib import Path

import numpy as np

from rogue_maze.agents import Rollouts
from rogue_maze.maze import Maze, all_pairs

from . import prompts as P

ENCODINGS = ("none", "veto", "learned", "prompt")


class Table:
    """Scores for one prompt prefix over the maze cells, filled on demand."""

    def __init__(self, n: int, d: int):
        self.logp = np.full((n, 4), np.nan, dtype=np.float32)
        self.state = np.zeros((n, d), dtype=np.float16)
        self.have = np.zeros(n, dtype=bool)


class LLMPlanner:
    def __init__(self, engine, m: Maze, cache_dir: Path, layer: int):
        self.e, self.m, self.layer = engine, m, layer
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.tables: dict[str, Table] = {}
        self._open: tuple[str, object] | None = None
        self.mass_min = 1.0
        self.D = all_pairs(m.adj)
        self.moves = [P.moves(m, i) for i in range(m.n)]
        self.nbr = np.full((m.n, 4), -1, dtype=np.int64)
        for i, mv in enumerate(self.moves):
            for k, j in mv:
                self.nbr[i, k] = j

    def key(self, goal: int, extra: str, old: int | None) -> str:
        blob = "|".join([self.e.name, str(self.layer), P.SYSTEM, P.task_prefix(self.m, old if old is not None else goal, extra),
                         P.state_suffix(self.m, 0, goal, self.D), str(old), str(goal)])
        return hashlib.sha256(blob.encode()).hexdigest()[:20]

    def table(self, goal: int, extra: str = "", old: int | None = None) -> tuple[str, Table]:
        k = self.key(goal, extra, old)
        if k not in self.tables:
            t = Table(self.m.n, self.e.model.config.hidden_size)
            f = self.dir / f"{k}.npz"
            if f.exists():
                d = np.load(f)
                t.logp, t.state, t.have = d["logp"], d["state"], d["have"]
            self.tables[k] = t
        return k, self.tables[k]

    def save(self) -> None:
        for k, t in self.tables.items():
            f = self.dir / f"{k}.npz"
            if f.exists() and np.load(f)["have"].sum() == t.have.sum():
                continue
            tmp = f.with_suffix(".tmp.npz")
            np.savez(tmp, logp=t.logp, state=t.state, have=t.have)
            tmp.rename(f)

    def need(self, cells, goal: int, extra: str = "", old: int | None = None, radius: int = 3) -> Table:
        """Make sure the scores for `cells` exist; also fill the cells around them so batches stay large."""
        k, t = self.table(goal, extra, old)
        miss = [int(c) for c in np.unique(cells) if not t.have[c]]
        if not miss:
            return t
        want, seen, q = [], set(miss), deque((c, 0) for c in miss)
        while q:
            c, d = q.popleft()
            if not t.have[c] and c != goal:
                want.append(c)
            if d < radius:
                for _, j in self.moves[c]:
                    if j not in seen:
                        seen.add(j)
                        q.append((j, d + 1))
        want += [c for c in miss if c == goal]
        if self._open is None or self._open[0] != k:
            text = self.e.chat(P.SYSTEM, P.task_prefix(self.m, old if old is not None else goal, extra))
            self._open = (k, self.e.open_prefix(text))
        suf = [P.state_suffix(self.m, c, goal, self.D) if old is None else P.update_suffix(self.m, c, old, goal, self.D) for c in want]
        lp, st = self.e.score(self._open[1], suf, list(P.OPTIONS), self.layer)
        assert np.isfinite(lp).all(), "non-finite score"
        self.mass_min = min(self.mass_min, float(np.exp(lp).sum(1).min()))
        t.logp[want], t.state[want], t.have[want] = lp, st, True
        return t

    def closed(self, start: int, goal: int, n: int, temp: float, rng: np.random.Generator, extra: str = "", enc: str = "none",
               zone: np.ndarray | None = None, probe=None, max_len: int = 200, old: int | None = None) -> Rollouts:
        """n sampled closed-loop paths. enc: none/prompt = the words alone decide; veto = moves into the zone are removed
        from outside; learned = moves are removed when `probe` reads "off limits" from the model's own state there."""
        if enc not in ENCODINGS:
            raise ValueError(enc)
        zone = self.m.in_zone() if zone is None else zone
        cur = np.full(n, start)
        used = np.zeros((n, self.m.n, 4), dtype=bool)
        active, arrived, stuck = np.ones(n, bool), np.zeros(n, bool), np.zeros(n, bool)
        paths = [[int(start)] for _ in range(n)]
        for _ in range(max_len):
            idx = np.flatnonzero(active)
            if not len(idx):
                break
            c = cur[idx]
            t = self.need(c, goal, extra, old)
            nb = self.nbr[c]
            ok = (nb >= 0) & ~used[idx, c]
            if enc == "veto":
                ok &= ~zone[np.maximum(nb, 0)]
            elif enc == "learned":
                look = np.unique(nb[nb >= 0])
                look = look[look != goal]
                if len(look):
                    t = self.need(look, goal, extra, old)
                bad = np.zeros(self.m.n, bool)
                if len(look):
                    bad[look] = probe(t.state[look].astype(np.float32))
                ok &= ~bad[np.maximum(nb, 0)]
            none_left = ~ok.any(1)
            stuck[idx[none_left]] = True
            active[idx[none_left]] = False
            u = np.where(ok, t.logp[c], -np.inf)
            if temp > 0:
                u = u / temp + rng.gumbel(size=u.shape)      # = sampling from softmax(log p / T) over allowed moves
            a = np.argmax(u, axis=1)
            go = idx[~none_left]
            ag = a[~none_left]
            cg = c[~none_left]
            used[go, cg, ag] = True
            cur[go] = self.nbr[cg, ag]
            for b in go:
                paths[b].append(int(cur[b]))
            done = cur[go] == goal
            arrived[go[done]] = True
            active[go[done]] = False
        return Rollouts(paths, arrived, stuck, np.zeros(n, bool))
