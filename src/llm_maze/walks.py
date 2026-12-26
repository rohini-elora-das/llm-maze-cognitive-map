"""Walk prompts: the sequence-of-observations-and-actions input from which a cognitive map must be inferred.

Each step is one place name and one compass word, for example " apple north river west lamp ...".
The text never contains coordinates, distances, the word maze, or any drawing of the layout."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rogue_maze.maze import Maze

from .prompts import moves


@dataclass
class Walk:
    cells: np.ndarray      # (T,) cell visited at each step
    acts: np.ndarray       # (T-1,) direction index
    name_of: np.ndarray    # (n,) index into the name list for each cell

    def text(self, names: list[str], dirs: tuple[str, ...]) -> str:
        out = [" " + names[self.name_of[self.cells[0]]]]
        for a, c in zip(self.acts, self.cells[1:]):
            out += [" " + dirs[a], " " + names[self.name_of[c]]]
        return "".join(out)


def random_walk(m: Maze, T: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Uniform random walk that avoids stepping straight back unless it is in a dead end."""
    cur, prev = int(rng.integers(m.n)), -1
    cells, acts = [cur], []
    opts = [moves(m, i) for i in range(m.n)]
    for _ in range(T - 1):
        o = [q for q in opts[cur] if q[1] != prev] or opts[cur]
        k, j = o[rng.integers(len(o))]
        acts.append(k)
        prev, cur = cur, j
        cells.append(cur)
    return np.array(cells), np.array(acts)


def make_walk(m: Maze, T: int, remap: int, seed_base: int, aliased: bool = False) -> Walk:
    """remap selects both a new assignment of the 144 names to cells and a new walk.
    aliased: only 72 names are used, each naming two cells that are far apart (the clone test)."""
    rng = np.random.default_rng([seed_base, m.seed, remap, 31 if aliased else 30])
    cells, acts = random_walk(m, T, rng)
    if not aliased:
        return Walk(cells, acts, rng.permutation(m.n))
    half = m.n // 2
    a, b = rng.permutation(m.n)[:half], None
    rest = np.setdiff1d(np.arange(m.n), a)
    b = rest[rng.permutation(half)]
    name_of = np.empty(m.n, dtype=int)
    name_of[a] = np.arange(half)
    name_of[b] = np.arange(half)
    return Walk(cells, acts, name_of)


def shuffled(w: Walk, seed: int) -> Walk:
    """Same words, same counts, random order: the control in which no map can be inferred."""
    rng = np.random.default_rng([seed, 77])
    return Walk(w.cells[rng.permutation(len(w.cells))], w.acts[rng.permutation(len(w.acts))], w.name_of)
