"""Recompute the published numbers from the stored raw records, without any language model (a few minutes).

    python -m llm_maze.verify [--gcml-maps]

Checks, for the pilot and the main run:
  files       every stored file is unchanged (SHA-256), and the predictions still match the code that tests them
  mazes       every maze and trip is generated again from its seed and equals the stored one
  behaviour   all rates of experiments 1 to 5, for the models and the GCML, from the per-trip records
  map tests   next-place prediction, same-name test, detector, and the place, wave, walls and path tests at the main layer
  transplant  the GCML planner is run again on every language-model map and on the controls
  tests       the 12 locked predictions, from the numbers recomputed above
  outputs     REPORT.md, the data in the app and the app page itself come out byte for byte the same
The GCML's own map (row 'gcml' of the reference and transplant tables) needs about 10 minutes of training: --gcml-maps.
Numbers for the other five layers, new names and the shuffled-text controls need the recordings (make main)."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .paths import REFERENCE, ROOT

os.environ["LLM_MAZE_RUNS"] = str(REFERENCE / "runs")

from rogue_maze.maze import generate, make_pairs  # noqa: E402

from . import analyze as A  # noqa: E402
from . import maptests as M  # noqa: E402
from .compact import FOLDER, unpack  # noqa: E402
from .compare import compare  # noqa: E402
from .config import CONFIRMATORY, EXPLORATORY, MODELS  # noqa: E402
from .hypotheses import run_tests  # noqa: E402
from .paths import split_dir  # noqa: E402
from .probe import metrics  # noqa: E402

FAILED = []
ROUND, SAMPLED = 0.02, 0.05


def check(name: str, ok: bool, note: str = "") -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {name}{'  ' + note if note else ''}", flush=True)
    if not ok:
        FAILED.append(name)


def same(name: str, new, ref, near: float = 0.0) -> None:
    """Equal up to 1e-6. Steps that solve equations or let the planner sample moves react to the last digit, which depends
    on the processor and the number of threads; `near` is the largest difference accepted for those, and it is always printed.
    Yes/no values, such as whether a prediction held, must be equal."""
    c = compare(json.loads(json.dumps(new)), ref, 1e-6)
    n, k = c["n"], len(c["diff"])
    if c["missing"]:
        check(name, False, f"missing {c['missing'][:3]}")
    elif not k:
        check(name, True, f"{n} numbers")
    else:
        where, worst = max(c["diff"].items(), key=lambda t: t[1])
        check(name, worst <= near, f"{n} numbers, {k} differ by at most {worst:.2g} ({'/'.join(where)})" + (f", {near} allowed" if near else ""))


def files() -> None:
    bad = []
    lines = (REFERENCE / "SHA256SUMS").read_text().splitlines()
    for ln in lines:
        h, f = ln.split("  ", 1)
        p = REFERENCE / f
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != h:
            bad.append(f)
    check("stored files unchanged", not bad, f"{len(lines)} files" + (f", changed: {bad[:5]}" if bad else ""))


def split(cfg, gcml_maps: bool) -> list[str]:
    warnings.filterwarnings("ignore", "Mean of empty slice")
    FAILED.clear()
    s = cfg.split
    ref = json.loads((split_dir(cfg) / "results.json").read_text())
    raw = {m: A.load(cfg, m, "behave") for m in MODELS}
    mz = {i: generate(cfg.maze, i) for i in cfg.maze_ids}
    ok = True
    for u in raw["qwen2.5-3b"]:
        i, st = u["meta"]["mid"], u["maze"]
        new = json.loads(json.dumps(mz[i].to_json()))
        ps = {(int(a), int(b)) for a, b in make_pairs(mz[i], cfg.maze, i).conflict}
        ok &= all(new[k] == st[k] for k in new if k in st) and all((a, b) in ps for _, a, b in st["pairs"])
    check(f"{s}: mazes and trips", ok, f"{len(mz)} mazes")
    mine = copy.deepcopy(ref)
    Z = np.load(FOLDER / f"{s}.npz")
    avg = {m: {i: unpack(g) for i, g in zip(cfg.maze_ids, Z[f"{m}|avg"])} for m in MODELS}
    rec = {m: {i: unpack(g) for i, g in zip(cfg.maze_ids, Z[f"{m}|rec"])} for m in MODELS}
    for m in MODELS:
        R = ref["models"][m]
        b = A.behaviour(cfg, m, raw[m])
        same(f"{s}: {m} behaviour", b, {k: R[k] for k in b})
        p, c = A.prediction(A.load(cfg, m, "record"))
        same(f"{s}: {m} next place and same name", {"pred": p, "clone": c}, {"pred": R["map"]["pred"], "clone": R["map"]["clone"]})
        pr = A.fields([metrics(*(Z[f"{m}|probe{i}|{k}"] for k in ("s", "y", "cell"))) for i in cfg.maze_ids])
        same(f"{s}: {m} detector", pr, R["probe"])
        lay, rc = (A.fields([A.one_map(x[i], mz[i]) for i in cfg.maze_ids]) for x in (avg[m], rec[m]))
        L0 = R["map"]["by_layer"][A.LAYER_INDEX]
        same(f"{s}: {m} map tests", {"map": lay, "recent": rc}, {"map": {k: L0[k] for k in lay}, "recent": {k: R["map"]["recent"][k] for k in rc}}, ROUND)
        mine["models"][m] |= b
        mine["models"][m]["map"] |= {"pred": p, "clone": c}
        mine["models"][m]["map"]["by_layer"][A.LAYER_INDEX] |= lay
        mine["models"][m]["map"]["recent"] |= rc
    same(f"{s}: GCML behaviour", A.gcml_behaviour(A.gcml_units(cfg, raw[next(iter(MODELS))])), ref["gcml"])
    maps = {m: {f"{k}_code_pca": dict(zip(cfg.maze_ids, Z[f"{m}|{k}|pca"])) for k in ("avg", "rec")} for m in MODELS}
    if gcml_maps:
        r = A.reference_maps(cfg, mz)
        same(f"{s}: GCML and perfect maps", {k: A.fields(r[k]) for k in ("gcml", "sr")}, {k: {f: v for f, v in ref["ref"][k].items() if f != "curve"} for k in ("gcml", "sr")}, ROUND)
    else:
        r = None
        sr = A.fields([A.one_map(M.sr_code(m), m) for m in mz.values()])
        same(f"{s}: perfect map", sr, {k: ref["ref"]["sr"][k] for k in sr}, ROUND)
    tp = A.transplant_summary(A.transplant(cfg, mz, maps, r))
    same(f"{s}: transplant", tp, {k: ref["transplant"][k] for k in tp}, SAMPLED)
    mine["transplant"] |= tp
    if "tests" in ref:
        same(f"{s}: locked predictions", run_tests(mine), ref["tests"], SAMPLED)
    return list(FAILED)


def outputs() -> None:
    kept = {f: f.read_bytes() for f in (ROOT / "REPORT.md", ROOT / "REPORT.html", ROOT / "app/data/manifest.json", ROOT / "app/dist/llm-maze-app.html")}
    for cmd in (["-m", "llm_maze.report"], ["-m", "llm_maze.bundle"], ["app/build.py"]):
        subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True, capture_output=True, env=os.environ | {"PYTHONPATH": str(ROOT / "src")})
    for f, old in kept.items():
        check(f"rebuilt {f.relative_to(ROOT)}", f.read_bytes() == old)


def main() -> int:
    files()
    outputs()
    with ProcessPoolExecutor(2) as ex:          # one process per run
        for bad in ex.map(split, (EXPLORATORY, CONFIRMATORY), ["--gcml-maps" in sys.argv] * 2):
            FAILED.extend(bad)
    print(f"\n{'Everything checked is reproduced.' if not FAILED else 'NOT reproduced: ' + ', '.join(FAILED)}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
