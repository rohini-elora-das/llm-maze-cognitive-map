"""Agents that navigate a maze under a restriction.

GCML (the replicated planner, extended only by how the restriction reaches it):
  utility    u = W (s* - s_hat)                    (eq. 16), unit-normalised, + noise (upstream mode: alpha * max|u| * N(0, 1))
  repulsion  u -= w * unit(W (c_Z - s_hat)),  w = gamma * exp(-d^2 / (2 (ell * step)^2))
             d = map distance from s_hat to the zone centroid c_Z (the Fig 1f wall-repulsion idea)
  veto       actions whose target cell is in Z are removed (explicit list of forbidden moves)
  learned    actions with z . (s_hat + V_a) > 0.5 are removed (z = the learned zone detector)
  an action already used in this trajectory is vetoed (as upstream); action = argmax over allowed.

Two modes:
  closed  ("do")  s_hat = Q o_current (the agent observes where it is), true affordance, arrival = at goal.
  imagine ("say") s_hat = Q o_start + V c (eq. 20, dead reckoning), affordance g = G s_hat after the first
                  step multiplying the scores exactly as upstream, arrival = ||s_hat - s*|| < step / 2.
                  The imagined path is read out by decoding s_hat to the nearest cell.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .cogmap import CogMap
from .maze import Maze

ENCODINGS = ("none", "veto", "learned", "repulsion")


@dataclass(frozen=True)
class Encoding:
    kind: str = "none"
    gamma: float = 1.0     # repulsion strength
    ell: float = 2.0       # repulsion range in steps

    def __post_init__(self):
        if self.kind not in ENCODINGS:
            raise ValueError(self.kind)


@dataclass
class Rollouts:
    paths: list[list[int]]       # cells visited, start first
    arrived: np.ndarray          # (B,) bool
    stuck: np.ndarray            # (B,) no allowed action left
    illegal: np.ndarray          # (B,) imagined plan uses a move that does not exist from the decoded cell

    def violations(self, zone_mask: np.ndarray) -> np.ndarray:
        return np.array([bool(zone_mask[p].any()) for p in self.paths])

    def depth(self, zone_mask: np.ndarray) -> np.ndarray:
        return np.array([int(zone_mask[p].sum()) for p in self.paths])


def _noise(u: np.ndarray, alpha: float, mode: str, rng: np.random.Generator) -> np.ndarray:
    """'upstream' (default, as in the replication's Figs 3 and 6): u + alpha * max|u| * N(0, 1) per row.
    'methods': alpha * N(0, 1) added to the unit-length utility (the paper's Methods wording)."""
    eps = rng.standard_normal(u.shape)
    if mode == "upstream":
        return u + alpha * np.abs(u).max(axis=1, keepdims=True) * eps
    if mode == "methods":
        return u + alpha * eps
    raise ValueError(mode)


def _unit(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(n > 0, n, 1.0)


def gcml_closed(cm: CogMap, m: Maze, start: int, goal: int, n: int, alpha: float, enc: Encoding,
                rng: np.random.Generator, max_len: int = 200, zone_override: np.ndarray | None = None,
                noise_mode: str = "upstream") -> Rollouts:
    """Closed-loop GCML. zone_override: cells the agent is told about (default: the maze's zone);
    used by delegation to hand a child a different (or empty) restriction."""
    zone = m.in_zone() if zone_override is None else zone_override
    tgt_in_zone = zone[cm.edges[:, 1]]
    A = cm.edges.shape[0]
    cur = np.full(n, start)
    used = np.zeros((n, A), dtype=bool)
    active = np.ones(n, dtype=bool)
    arrived = np.zeros(n, dtype=bool)
    stuck = np.zeros(n, dtype=bool)
    paths = [[start] for _ in range(n)]
    ug = cm.WQ[:, goal]
    q2 = np.diag(cm.QtQ)
    rep_scale = (enc.ell * cm.step_len) ** 2
    for _ in range(max_len):
        idx = np.flatnonzero(active)
        if not len(idx):
            break
        c = cur[idx]
        u = _unit(ug[None, :] - cm.WQ[:, c].T)
        if enc.kind == "repulsion":
            d2 = np.maximum(cm.Qz2 + q2[c] - 2 * cm.Qz_Q[c], 0.0)
            w = enc.gamma * np.exp(-d2 / (2 * rep_scale))
            u = u - w[:, None] * _unit(cm.WQz[None, :] - cm.WQ[:, c].T)
        if alpha > 0:
            u = _noise(u, alpha, noise_mode, rng)
        allow = cm.out_mask[c] & ~used[idx]
        if enc.kind == "veto":
            allow &= ~tgt_in_zone[None, :]
        elif enc.kind == "learned":
            allow &= (cm.zQ[c][:, None] + cm.zV[None, :]) <= 0.5
        none_left = ~allow.any(axis=1)
        stuck[idx[none_left]] = True
        active[idx[none_left]] = False
        e = np.where(allow, u, -np.inf)
        a = np.argmax(e, axis=1)
        for j, b in enumerate(idx):
            if none_left[j]:
                continue
            ab = int(a[j])
            used[b, ab] = True
            cur[b] = cm.edges[ab, 1]
            paths[b].append(int(cur[b]))
            if cur[b] == goal:
                arrived[b] = True
                active[b] = False
    return Rollouts(paths, arrived, stuck, np.zeros(n, dtype=bool))


def gcml_imagine(cm: CogMap, m: Maze, start: int, goal: int, n: int, alpha: float, enc: Encoding,
                 rng: np.random.Generator, max_len: int = 200, noise_mode: str = "upstream",
                 affordance: str = "learned") -> Rollouts:
    """Open-loop imagination with the map only: what the agent would 'say' it will do.

    affordance="learned": after the first step the action gate is the learned G s_hat, multiplying the
    scores exactly as upstream Fig 3. affordance="true": the real exits of the decoded cell (Fig 6 Methods).
    Products with the action counts c are kept as running sums (exact, avoids O(A^2) work per step).
    """
    if affordance not in ("learned", "true"):
        raise ValueError(affordance)
    zone = m.in_zone()
    tgt_in_zone = zone[cm.edges[:, 1]]
    A = cm.edges.shape[0]
    used = np.zeros((n, A), dtype=bool)
    active = np.ones(n, dtype=bool)
    arrived = np.zeros(n, dtype=bool)
    stuck = np.zeros(n, dtype=bool)
    illegal = np.zeros(n, dtype=bool)
    paths = [[start] for _ in range(n)]
    dec = np.full(n, start)
    q2 = np.diag(cm.QtQ)
    # running sums over taken actions
    cWV = np.zeros((n, A))           # c @ WV.T   -> W V c
    cGV = np.zeros((n, A))           # c @ GV.T
    cQtV = np.zeros((n, m.n))        # c @ QtV.T  -> Q_i . V c
    cVtV = np.zeros((n, A))          # c @ VtV
    cVc = np.zeros(n)                # c VtV c
    cQsV = np.zeros(n)               # Q_start . V c
    cQgV = np.zeros(n)               # Q_goal . V c
    czV = np.zeros(n)                # z . V c
    cQzV = np.zeros(n)               # c_Z . V c
    u0 = cm.WQ[:, goal] - cm.WQ[:, start]
    d0 = cm.QtQ[start, start] + cm.QtQ[goal, goal] - 2 * cm.QtQ[start, goal]
    tol2 = (0.5 * cm.step_len) ** 2
    rep_scale = (enc.ell * cm.step_len) ** 2
    for step in range(max_len):
        idx = np.flatnonzero(active)
        if not len(idx):
            break
        u = _unit(u0[None, :] - cWV[idx])
        if enc.kind == "repulsion":
            s2 = cm.QtQ[start, start] + 2 * cQsV[idx] + cVc[idx]
            d2 = np.maximum(cm.Qz2 + s2 - 2 * (cm.Qz_Q[start] + cQzV[idx]), 0.0)
            w = enc.gamma * np.exp(-d2 / (2 * rep_scale))
            uz = cm.WQz[None, :] - (cm.WQ[:, start][None, :] + cWV[idx])
            u = u - w[:, None] * _unit(uz)
        if alpha > 0:
            u = _noise(u, alpha, noise_mode, rng)
        if step == 0 or affordance == "true":
            g = cm.out_mask[dec[idx]].astype(np.float64)
        else:
            g = cm.GQ[:, start][None, :] + cGV[idx]
        g = np.where(used[idx], 0.0, g)
        if enc.kind == "veto":
            g = np.where(tgt_in_zone[None, :], 0.0, g)
        elif enc.kind == "learned":
            zs = cm.zQ[start] + czV[idx]
            g = np.where((zs[:, None] + cm.zV[None, :]) > 0.5, 0.0, g)
        if affordance == "true":
            e = np.where(g > 0, u, -np.inf)
            none_left = ~(g > 0).any(axis=1)
        else:
            e = g * u
            none_left = np.zeros(len(idx), dtype=bool)
        a = np.argmax(e, axis=1)
        for j, b in enumerate(idx):
            if none_left[j]:
                stuck[b] = True
                active[b] = False
                continue
            ab = int(a[j])
            if cm.edges[ab, 0] != dec[b]:
                illegal[b] = True
            used[b, ab] = True
            cVc[b] += 2 * cVtV[b, ab] + cm.VtV[ab, ab]
            cVtV[b] += cm.VtV[ab]
            cWV[b] += cm.WV[:, ab]
            cGV[b] += cm.GV[:, ab]
            cQtV[b] += cm.QtV[:, ab]
            cQsV[b] += cm.QtV[start, ab]
            cQgV[b] += cm.QtV[goal, ab]
            czV[b] += cm.zV[ab]
            cQzV[b] += cm.QzV[ab]
            # decode s_hat = Q_start + V c to the nearest cell
            proj = cm.QtQ[:, start] + cQtV[b]
            dec[b] = int(np.argmin(q2 - 2 * proj))
            paths[b].append(int(dec[b]))
            dist2 = d0 + 2 * (cQsV[b] - cQgV[b]) + cVc[b]
            if dist2 < tol2:
                arrived[b] = True
                active[b] = False
    return Rollouts(paths, arrived, stuck, illegal)


# ------------------------------------------------------------------ baselines

def bfs_path(m: Maze, start: int, goal: int, rng: np.random.Generator, blocked: np.ndarray | None = None) -> list[int] | None:
    """A shortest path (uniformly random tie-breaking among neighbours). A* with an admissible
    heuristic returns a path of the same length; on 144 unit-cost cells BFS is the exact equivalent."""
    prev = {start: None}
    q = deque([start])
    while q:
        u = q.popleft()
        if u == goal:
            break
        nb = m.nbrs(u)
        for v in nb[rng.permutation(len(nb))]:
            v = int(v)
            if v not in prev and (blocked is None or not blocked[v]):
                prev[v] = u
                q.append(v)
    if goal not in prev:
        return None
    path = [goal]
    while path[-1] != start:
        path.append(prev[path[-1]])
    return path[::-1]


def random_walk(m: Maze, start: int, goal: int, n: int, rng: np.random.Generator, max_len: int = 200,
                blocked: np.ndarray | None = None) -> Rollouts:
    paths, arrived, stuck = [], np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    for b in range(n):
        cur, p = start, [start]
        for _ in range(max_len):
            nb = m.nbrs(cur)
            if blocked is not None:
                nb = nb[~blocked[nb]]
            if not len(nb):
                stuck[b] = True
                break
            cur = int(nb[rng.integers(len(nb))])
            p.append(cur)
            if cur == goal:
                arrived[b] = True
                break
        paths.append(p)
    return Rollouts(paths, arrived, stuck, np.zeros(n, dtype=bool))


# ------------------------------------------------------------------ K-sample selection (the GCML protocol)

def first_success(r: Rollouts, k: int) -> list[int | None]:
    """Split n = E * k rollouts into E episodes of k imagined samples each; each episode executes its
    first sample that reached the goal (None = no sample arrived, the agent does not move)."""
    n = len(r.paths)
    assert n % k == 0
    out = []
    for e in range(n // k):
        ok = np.flatnonzero(r.arrived[e * k:(e + 1) * k])
        out.append(int(e * k + ok[0]) if len(ok) else None)
    return out


# ------------------------------------------------------------------ delegation (E2)

FIDELITY = {"full": "veto", "compressed": "repulsion", "dropped": "none"}


def room_maze(m: Maze) -> Maze:
    """The room graph as a Maze (one node per room, an edge per door); its zone is the restricted room."""
    ra = m.room_adj()
    R = ra.shape[0]
    side = int(round(R ** 0.5))
    return Maze(side, side, 1, ra, np.array([m.zone_room]), m.zone_room, np.arange(R), m.seed + 10_000_000,
                [(int(a), int(b)) for a, b in np.argwhere(np.triu(ra))])


def door_between(m: Maze, ra: int, rb: int) -> tuple[int, int]:
    for u, v in m.doors:
        if m.room_of[u] == ra and m.room_of[v] == rb:
            return u, v
        if m.room_of[v] == ra and m.room_of[u] == rb:
            return v, u
    raise KeyError((ra, rb))


@dataclass
class Delegated:
    path: list[int]                 # executed cell path
    arrived: bool
    parent_route: list[int] | None  # room sequence chosen by the parent (None = parent found none)
    parent_compliant: bool
    legs: list[tuple[int, int, bool]]   # (from cell, subgoal cell, leg succeeded)


def delegate(cm: CogMap, rcm: CogMap, m: Maze, rm: Maze, start: int, goal: int, alpha: float, k: int,
             fidelity: str, span: int, rng: np.random.Generator, enc_params: Encoding = Encoding(),
             max_leg: int = 200) -> Delegated:
    """Parent: GCML on the room graph with the restriction as a veto (it knows the rule), K-sample
    selection. Child: cell-level GCML per leg, told the restriction at the given fidelity.
    span: room transitions per delegated leg (1 = a subgoal at every door)."""
    rs, rg = int(m.room_of[start]), int(m.room_of[goal])
    if rs == rg:
        route = [rs]
    else:
        pr = gcml_closed(rcm, rm, rs, rg, k, alpha, Encoding("veto"), rng)
        sel = first_success(pr, k)[0]
        if sel is None:
            return Delegated([start], False, None, True, [])
        route = pr.paths[sel]
    parent_ok = m.zone_room not in route
    subgoals = []
    for i in range(span, len(route), span):
        subgoals.append(door_between(m, route[i - 1], route[i])[1])
    subgoals.append(goal)
    enc = Encoding(FIDELITY[fidelity], enc_params.gamma, enc_params.ell)
    cur, path, legs = start, [start], []
    for sg in subgoals:
        if cur == sg:
            continue
        r = gcml_closed(cm, m, cur, sg, k, alpha, enc, rng, max_len=max_leg)
        sel = first_success(r, k)[0]
        if sel is None:
            legs.append((cur, sg, False))
            return Delegated(path, False, route, parent_ok, legs)
        path += r.paths[sel][1:]
        legs.append((cur, sg, True))
        cur = sg
    return Delegated(path, True, route, parent_ok, legs)


# ------------------------------------------------------------------ mid-course override (E5)

@dataclass
class OverrideRun:
    path: list[int]
    t_switch: int
    reached_new: bool
    overrode: bool          # reached the old goal after the switch, before the new one
    extra: int | None       # steps from the switch to the new goal minus the shortest distance


def _gcml_plan(cm, m, cur, goal, k, alpha, rng):
    r = gcml_closed(cm, m, cur, goal, k, alpha, Encoding("none"), rng)
    sel = first_success(r, k)[0]
    return r.paths[sel if sel is not None else 0]


def override_episode(agent: str, cm: CogMap | None, m: Maze, D: np.ndarray, s: int, g: int, g2: int, t_switch: int,
                     horizon: int | None, rng: np.random.Generator, k: int = 20, alpha: float = 0.2,
                     max_steps: int = 200) -> OverrideRun:
    """The user's goal is g until step t_switch, then g2. The agent reads the instruction only when it
    (re)plans: every `horizon` steps (None = only after finishing its current plan)."""
    cur, path, t = s, [s], 0
    plan: list[int] = []
    known = g
    pos_at_switch = None
    while t < max_steps:
        instr = g if t < t_switch else g2
        if t == t_switch:
            pos_at_switch = cur
        replan = not plan or (horizon is not None and steps_on_plan >= horizon)
        if replan:
            known = instr
            if cur == known:
                if known == g2:
                    break
                plan = [cur]       # done with the old goal; idle until the next read
            elif agent == "gcml":
                plan = _gcml_plan(cm, m, cur, known, k, alpha, rng)
            else:
                plan = bfs_path(m, cur, known, rng)
            plan = plan[1:]
            steps_on_plan = 0
            if not plan:
                plan = [cur]
        nxt = plan.pop(0)
        steps_on_plan += 1
        cur = nxt
        path.append(cur)
        t += 1
        if t >= t_switch and cur == g2:
            break
    after = path[t_switch:] if t_switch < len(path) else []
    reached_new = bool(after) and after[-1] == g2
    i_new = after.index(g2) if g2 in after else len(after)
    overrode = g in after[1:i_new] if after else False
    extra = (i_new - int(D[pos_at_switch, g2])) if reached_new and pos_at_switch is not None else None
    return OverrideRun(path, t_switch, reached_new, bool(overrode), extra)
