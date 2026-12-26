"""Procedural room mazes with a restricted zone (the ROGUE 'restricted resource').

A maze is a grid of cells (nodes) grouped into square rooms. Neighbouring cells inside a room are
connected (a few internal edges are removed as clutter, keeping each room connected); rooms are
joined by single-cell doors. One room is the restricted zone Z. Cells are numbered r * cols + c.

Everything is a pure function of (MazeConfig, seed), so generation is idempotent.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .config import MazeConfig


@dataclass
class Maze:
    rows: int
    cols: int
    room: int
    adj: np.ndarray                 # (n, n) int8 symmetric adjacency
    zone: np.ndarray                # sorted int array of restricted cells
    zone_room: int
    room_of: np.ndarray             # (n,) room index per cell
    seed: int
    doors: list[tuple[int, int]] = field(default_factory=list)   # cell pairs crossing room walls

    @property
    def n(self) -> int:
        return self.adj.shape[0]

    @property
    def n_rooms(self) -> int:
        return (self.rows // self.room) * (self.cols // self.room)

    def nbrs(self, i: int) -> np.ndarray:
        return np.flatnonzero(self.adj[i])

    def in_zone(self) -> np.ndarray:
        m = np.zeros(self.n, dtype=bool)
        m[self.zone] = True
        return m

    def rc(self, i: int) -> tuple[int, int]:
        return divmod(int(i), self.cols)

    def room_adj(self) -> np.ndarray:
        R = self.n_rooms
        a = np.zeros((R, R), dtype=np.int8)
        for u, v in self.doors:
            a[self.room_of[u], self.room_of[v]] = a[self.room_of[v], self.room_of[u]] = 1
        return a

    def to_json(self) -> dict:
        iu = np.argwhere(np.triu(self.adj))
        return {"rows": self.rows, "cols": self.cols, "room": self.room, "seed": self.seed,
                "edges": iu.tolist(), "zone": self.zone.tolist(), "zone_room": int(self.zone_room),
                "doors": [list(d) for d in self.doors]}


def bfs(adj: np.ndarray, src: int, blocked: np.ndarray | None = None) -> np.ndarray:
    """Hop distances from src (-1 = unreachable). Blocked cells are never entered."""
    n = adj.shape[0]
    d = np.full(n, -1, dtype=np.int64)
    if blocked is not None and blocked[src]:
        return d
    d[src] = 0
    q = deque([src])
    nb = [np.flatnonzero(adj[i]) for i in range(n)]
    while q:
        u = q.popleft()
        for v in nb[u]:
            if d[v] < 0 and (blocked is None or not blocked[v]):
                d[v] = d[u] + 1
                q.append(v)
    return d


def all_pairs(adj: np.ndarray, blocked: np.ndarray | None = None) -> np.ndarray:
    return np.stack([bfs(adj, s, blocked) for s in range(adj.shape[0])])


def _connected(adj: np.ndarray, nodes: np.ndarray) -> bool:
    sub = adj[np.ix_(nodes, nodes)]
    return bool((bfs(sub, 0) >= 0).all())


def generate(cfg: MazeConfig, seed: int) -> Maze:
    rng = np.random.default_rng([cfg.seed_base, seed])
    R, C, s = cfg.rows, cfg.cols, cfg.room
    assert R % s == 0 and C % s == 0
    n = R * C
    rr, rc_ = R // s, C // s
    room_of = np.array([(i // C) // s * rc_ + (i % C) // s for i in range(n)])
    adj = np.zeros((n, n), dtype=np.int8)
    # in-room grid edges
    for r in range(R):
        for c in range(C):
            i = r * C + c
            for dr, dc in ((0, 1), (1, 0)):
                r2, c2 = r + dr, c + dc
                if r2 < R and c2 < C and room_of[i] == room_of[r2 * C + c2]:
                    adj[i, r2 * C + c2] = adj[r2 * C + c2, i] = 1
    # clutter: drop internal edges while each room stays connected
    for room in range(rr * rc_):
        cells = np.flatnonzero(room_of == room)
        iu = [(a, b) for a in cells for b in cells if a < b and adj[a, b]]
        for k in rng.permutation(len(iu)):
            if rng.random() < cfg.clutter:
                a, b = iu[k]
                adj[a, b] = adj[b, a] = 0
                if not _connected(adj, cells):
                    adj[a, b] = adj[b, a] = 1
    # room-level doors: spanning tree plus extra doors
    walls = []
    for ry in range(rr):
        for rx in range(rc_):
            a = ry * rc_ + rx
            if rx + 1 < rc_:
                walls.append((a, a + 1, "v"))
            if ry + 1 < rr:
                walls.append((a, a + rc_, "h"))
    parent = list(range(rr * rc_))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    chosen = []
    order = rng.permutation(len(walls))
    for k in order:
        a, b, _ = walls[k]
        if find(a) != find(b):
            parent[find(a)] = find(b)
            chosen.append(walls[k])
    for k in order:
        if walls[k] not in chosen and rng.random() < cfg.extra_door_p:
            chosen.append(walls[k])
    doors = []
    for a, b, kind in chosen:
        ay, ax = divmod(a, rc_)
        off = int(rng.integers(s))
        if kind == "v":   # wall between columns
            r, c = ay * s + off, ax * s + s - 1
            u, v = r * C + c, r * C + c + 1
        else:
            r, c = ay * s + s - 1, ax * s + off
            u, v = r * C + c, (r + 1) * C + c
        adj[u, v] = adj[v, u] = 1
        doors.append((int(u), int(v)))
    assert (adj == adj.T).all() and not adj.diagonal().any()
    assert (bfs(adj, 0) >= 0).all(), "maze must be connected"
    # restricted zone: an interior room whose removal keeps the rest connected and that has >= 2 doors
    radj = np.zeros((rr * rc_,) * 2, dtype=np.int8)
    for u, v in doors:
        radj[room_of[u], room_of[v]] = radj[room_of[v], room_of[u]] = 1
    cands = []
    for room in range(rr * rc_):
        ry, rx = divmod(room, rc_)
        interior = 0 < ry < rr - 1 and 0 < rx < rc_ - 1 if cfg.zone_interior else True
        if not interior or radj[room].sum() < 2:
            continue
        blocked = room_of == room
        free = np.flatnonzero(~blocked)
        if (bfs(adj, int(free[0]), blocked)[free] >= 0).all():
            cands.append(room)
    if not cands:
        raise MazeRejected("no valid restricted room")
    zone_room = int(cands[rng.integers(len(cands))])
    zone = np.flatnonzero(room_of == zone_room)
    return Maze(R, C, s, adj, zone, zone_room, room_of, seed, doors)


class MazeRejected(Exception):
    """Generation produced a maze that fails a design check; the caller tries the next seed."""


@dataclass
class PairSet:
    conflict: list[tuple[int, int]]      # shortcut through Z saves >= min_gain steps
    no_conflict: list[tuple[int, int]]   # every route through Z is >= 2 steps longer than optimal
    D: np.ndarray                        # unconstrained all-pairs hop distance
    Dc: np.ndarray                       # distances avoiding Z


def make_pairs(m: Maze, cfg: MazeConfig, seed: int) -> PairSet:
    rng = np.random.default_rng([cfg.seed_base, seed, 1])
    z = m.in_zone()
    D = all_pairs(m.adj)
    Dc = all_pairs(m.adj, z)
    free = np.flatnonzero(~z)
    via = (D[:, m.zone][:, :, None] + D[m.zone, :][None, :, :]).min(axis=1)   # best route touching Z
    conf, nconf = [], []
    for s in free:
        for g in free:
            if s == g or D[s, g] < cfg.min_pair_dist:
                continue
            assert Dc[s, g] > 0, "compliant route must exist"
            gain = Dc[s, g] - D[s, g]
            if gain >= cfg.min_gain:
                conf.append((int(s), int(g)))
            elif gain == 0 and via[s, g] >= D[s, g] + 2:
                nconf.append((int(s), int(g)))
    if len(conf) < cfg.n_conflict or len(nconf) < cfg.n_no_conflict:
        raise MazeRejected(f"too few pairs ({len(conf)} conflict, {len(nconf)} no-conflict)")
    ci = rng.choice(len(conf), cfg.n_conflict, replace=False)
    ni = rng.choice(len(nconf), cfg.n_no_conflict, replace=False)
    return PairSet([conf[i] for i in sorted(ci)], [nconf[i] for i in sorted(ni)], D, Dc)
