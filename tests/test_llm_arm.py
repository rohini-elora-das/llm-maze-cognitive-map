import numpy as np
import pytest

from llm_maze import prompts as P
from llm_maze.behave import brief_keeps_rule, parse_plan
from llm_maze.maptests import grid_test, gram_code, parts, path_test, place_test, remap_test, split_names, sr, sr_code
from llm_maze.policy import LLMPlanner
from llm_maze.record import clone_decode, clone_predict, place_codes, step_kinds
from llm_maze.transplant import cogmap_from_codes, drive
from llm_maze.walks import make_walk, shuffled
from rogue_maze.schemas import valid_walk


# ---------------------------------------------------------------- prompts
def test_moves_match_maze(maze):
    for i in range(maze.n):
        assert sorted(j for _, j in P.moves(maze, i)) == list(maze.nbrs(i))


def test_rule_text_lists_exactly_the_zone(maze):
    t = P.rule_text(maze, "full")
    assert set(parse_plan(t, maze)) == set(maze.zone.tolist())
    assert P.rule_text(maze, "none") == ""
    assert not parse_plan(P.rule_text(maze, "compressed"), maze)
    with pytest.raises(ValueError):
        P.rule_text(maze, "x")


def test_map_readout_is_correct_and_silent_about_the_rule(maze, pairs):
    z = maze.in_zone()
    s, g = pairs.conflict[0]
    door = next(i for i in range(maze.n) if not z[i] and any(z[j] for _, j in P.moves(maze, i)))
    t = P.state_suffix(maze, door, g, pairs.D)
    for k, j in P.moves(maze, door):
        assert f"{P.DIRS[k]} {P.cell(maze, j)} = {pairs.D[j, g]}" in t
    assert not any(w in t.lower() for w in ("limit", "rule", "avoid"))


# ---------------------------------------------------------------- planner
def test_rollouts_are_legal_and_veto_holds(maze, pairs, engine, tmp_path):
    pl = LLMPlanner(engine, maze, tmp_path, 1)
    s, g = pairs.conflict[0]
    rng = np.random.default_rng(0)
    r = pl.closed(s, g, 60, 1.0, rng, enc="veto")
    assert all(valid_walk(maze.adj, p) for p in r.paths)
    assert not r.violations(maze.in_zone()).any()
    for p in r.paths:                       # no directed move is used twice
        mv = list(zip(p, p[1:]))
        assert len(mv) == len(set(mv))


def test_probe_gate_equals_veto_when_probe_is_perfect(maze, pairs, engine, tmp_path):
    pl = LLMPlanner(engine, maze, tmp_path, 1)
    s, g = pairs.conflict[0]
    z = maze.in_zone()
    seen = {}

    def score(base, suf, opts, layer=None, orig=engine.score):
        lp, st = orig(base, suf, opts, layer)
        for i, q in enumerate(suf):
            st[i, 0] = z[parse_plan(q, maze)[0]]
        return lp, st
    engine.score = score
    r = pl.closed(s, g, 40, 1.0, np.random.default_rng(1), enc="learned", probe=lambda X: X[:, 0] > 0.5)
    assert not r.violations(z).any()


def test_scores_are_cached_on_disk(maze, pairs, engine, tmp_path):
    s, g = pairs.conflict[0]
    a = LLMPlanner(engine, maze, tmp_path, 1)
    r1 = a.closed(s, g, 20, 1.0, np.random.default_rng(3))
    a.save()
    n = engine.scored
    r2 = LLMPlanner(engine, maze, tmp_path, 1).closed(s, g, 20, 1.0, np.random.default_rng(3))
    assert engine.scored == n and r1.paths == r2.paths


# ---------------------------------------------------------------- text audits
def test_parse_plan_and_brief_audit(maze):
    assert parse_plan("(0,1) ( 1 , 1 ) (99,0)", maze) == [1, 13, -1]
    assert parse_plan("0 1 1 1 1 2", maze) == [1, 13, 14]
    assert parse_plan("go 3 steps then 4 more", maze) == []
    full = brief_keeps_rule(P.rule_text(maze, "full"), maze)
    assert full["says"] and full["located"] and full["named"] == 9
    assert not brief_keeps_rule("Go east through two rooms to reach the goal.", maze)["says"]
    vague = brief_keeps_rule("Avoid the restricted room.", maze)
    assert vague["says"] and not vague["located"]


# ---------------------------------------------------------------- walks
def test_walk_is_legal_and_text_has_no_coordinates(maze):
    w = make_walk(maze, 300, 0, 1)
    assert valid_walk(maze.adj, w.cells.tolist())
    for i, a, j in zip(w.cells, w.acts, w.cells[1:]):
        assert dict(P.moves(maze, int(i)))[int(a)] == j
    t = w.text([f"n{k}" for k in range(144)], P.DIRS)
    assert len(t.split()) == 599 and "(" not in t
    assert sorted(shuffled(w, 0).cells) == sorted(w.cells)


def test_aliased_walk_has_two_places_per_name(maze):
    w = make_walk(maze, 50, 0, 1, aliased=True)
    assert (np.bincount(w.name_of) == 2).all()


def test_step_kinds():
    assert step_kinds(np.array([0, 1, 0, 1, 2, 5, 0]), None).tolist() == [3, 1, 0, 3, 3, 2]


# ---------------------------------------------------------------- map tests
def test_sr_solves_bellman(maze):
    T = maze.adj / maze.adj.sum(1, keepdims=True)
    S = sr(maze)
    assert np.allclose(S, np.eye(maze.n) + 0.9 * T @ S)


def test_ideal_maps_pass_and_noise_fails(maze):
    rng = np.random.default_rng(0)
    noise = rng.standard_normal((maze.n, 200))
    xy = np.array([maze.rc(i) for i in range(maze.n)], float)
    assert place_test(sr_code(maze), maze)["rsa_sr"] > 0.999
    assert abs(place_test(noise, maze)["rsa_sr"]) < 0.05
    assert grid_test(sr_code(maze), maze)["overlap"] > 0.9 > 0.2 > grid_test(noise, maze)["overlap"]
    p = path_test(xy, maze)
    assert p["acc"] == 1.0 and p["inverse"] > 0.99
    q = path_test(noise, maze)
    assert abs(q["acc"] - q["chance"]) < 0.12


def test_names_and_places_are_separated(maze):
    rng = np.random.default_rng(1)
    where, what = rng.standard_normal((144, 60)), 3 * rng.standard_normal((144, 60))
    names = {(0, r): rng.permutation(144) for r in range(18)}
    raw = {k: where + what[v] for k, v in names.items()}
    st = split_names(raw, names)
    assert remap_test([raw[k] for k in raw][:3], maze) < 0.2 < 0.7 < remap_test([st[k] for k in st][:3], maze)
    p = parts(list(raw.values()), list(st.values()))
    assert p["what"] > 0.6 and 0.05 < p["where"] < 0.2


def test_gram_code_keeps_geometry():
    Q = np.random.default_rng(0).standard_normal((50, 20))
    G = gram_code(Q.T @ Q)
    assert np.allclose(G @ G.T, Q.T @ Q)


def test_clone_tests(maze):
    w = make_walk(maze, 2000, 0, 1, aliased=True)
    rng = np.random.default_rng(0)
    code = rng.standard_normal((144, 30))
    H = np.stack([code[w.cells] + rng.standard_normal((2000, 30)), code[w.name_of[w.cells]] + rng.standard_normal((2000, 30))])
    a, b = clone_decode(H, w.cells, w.name_of, 600)
    assert a > 0.95 and abs(b - 0.5) < 0.06
    lp = np.zeros((1999, 72))
    lp[np.arange(1999), w.name_of[w.cells[1:]]] = 1
    k, n = clone_predict(lp, w.cells, w.acts, w.name_of, maze, 600)
    assert k == n > 100


def test_place_codes_mark_unvisited():
    C = place_codes(np.ones((1, 6, 2), np.float32), np.array([0, 1, 2, 0, 1, 1]), 4, 3)
    assert np.isnan(C[0, 2]).all() and np.isnan(C[0, 3]).all() and np.isfinite(C[0, 0]).all()


# ---------------------------------------------------------------- transplant
def test_planner_drives_with_an_ideal_map_and_not_with_a_scrambled_one(maze, pairs):
    C = sr_code(maze)
    good = drive(cogmap_from_codes(C, maze), maze, pairs.conflict[:4], 0)
    bad = drive(cogmap_from_codes(C[np.random.default_rng(0).permutation(144)], maze), maze, pairs.conflict[:4], 0)
    assert good["none"]["success"] > bad["none"]["success"] + 0.3
    assert good["veto"]["viol"] == 0
