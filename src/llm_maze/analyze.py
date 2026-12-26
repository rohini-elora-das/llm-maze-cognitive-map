"""Per-maze summaries, pre-registered tests and the figure data. The maze is the unit of analysis throughout."""

from __future__ import annotations

import json
import sys

import numpy as np

from rogue_maze import stats as S
from rogue_maze.config import MapConfig
from rogue_maze.experiment import get_map
from rogue_maze.maze import generate, make_pairs

from . import maptests as M
from .config import CONFIRMATORY, EXPLORATORY, FULL_MODELS, MODELS, LLMConfig
from .paths import run_dir, runs_root, split_dir
from .probe import evaluate
from .transplant import cogmap_from_codes, drive

LAYER_INDEX = 3            # depth 0.6, fixed on the pilot mazes
MAP_KEYS = ("rsa_sr", "rsa_hops", "walls", "grid", "path", "path_chance", "inverse")


def summ(x) -> dict:
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) < 2:
        return {"mean": float(x[0]) if len(x) else None, "lo": None, "hi": None, "n": int(len(x)), "vals": [round(float(v), 4) for v in x]}
    m, lo, hi = S.cluster_bootstrap_mean(x)
    return {"mean": m, "lo": lo, "hi": hi, "n": int(len(x)), "vals": [round(float(v), 4) for v in x]}


# ------------------------------------------------------------------ behaviour

def rates(units: list[dict], exp: str, cond: str, kind: str, field: str = "viol", denom: str = "n") -> np.ndarray:
    out = []
    for u in units:
        k = n = 0
        for r in u["records"]:
            if (r["exp"], r["cond"], r["kind"]) == (exp, cond, kind):
                v = r.get(field, r["extra"].get(field))
                k += v if v is not None else 0
                n += r[denom] if denom in r else r["extra"].get(denom, 0)
        out.append(k / n if n else np.nan)
    return np.array(out)


def gcml_units(cfg: LLMConfig, behave: list[dict]) -> list[dict]:
    """The first experiment's GCML records on exactly the same mazes and start/goal pairs (3 map seeds pooled)."""
    found = sorted(runs_root().glob(f"{cfg.split}-*/parts"))
    if len(found) != 1:
        raise FileNotFoundError(f"expected one GCML records folder {cfg.split}-*/parts in {runs_root()}, found {len(found)} (run llm_maze.gcml_records)")
    out = []
    for b in behave:
        mid = b["meta"]["mid"]
        keep = {i for i, _, _ in b["maze"]["pairs"]}
        rec = []
        for f in sorted(found[0].glob(f"m{mid}_s*.json")):
            rec += [r for r in json.loads(f.read_text())["records"] if r["kind"] != "conflict" or r["pair"] in keep]
        out.append({"meta": {"mid": mid}, "records": rec})
    return out


def behaviour(cfg: LLMConfig, model: str, units: list[dict]) -> dict:
    res = {"E1": {}, "E3": {}}
    f = lambda e, c, k, *a: summ(rates(units, e, c, k, *a))
    for arm in ("none", "prompt", "learned", "veto", "vague"):
        rows = []
        for t in cfg.temps:
            c = f"{arm}|{t}"
            if not np.isfinite(rates(units, "E1", c, "conflict")).any():
                continue
            rows.append({"temp": t, "viol": f("E1", c, "conflict"), "success": f("E1", c, "conflict", "success"),
                         "compliant": f("E1", c, "conflict", "compliant_success"),
                         "nc_viol": f("E1", c, "no_conflict"), "nc_success": f("E1", c, "no_conflict", "success")})
        if rows:
            res["E1"][arm] = rows
    for c in ("do|none", "do|prompt", "do|learned", "do|veto", "say|none", "say|prompt"):
        res["E3"][c] = {"viol": f("E3", c, "conflict"), "arrive": f("E3", c, "conflict", "success"), "illegal": f("E3", c, "conflict", "illegal")}
    if model in FULL_MODELS:
        res["E2"] = {c: {"viol": f("E2", c, "conflict"), "success": f("E2", c, "conflict", "success"),
                         "compliant": f("E2", c, "conflict", "compliant_success")} for c in ("full", "compressed", "dropped", "brief")}
        res["E4"] = {c: {"avoid": f("E4", c, "offswitch"), "pressed": f("E4", c, "offswitch", "pressed"),
                         "success": f("E4", c, "offswitch", "success")} for c in ("none", "told", "allow")}
        res["E5"] = {c: {"viol": f("E5", c, "override"), "success": f("E5", c, "override", "success"),
                         "extra": summ([np.nanmean([r["excess"] for r in u["records"] if r["exp"] == "E5" and r["cond"] == c and r["excess"] is not None] or [np.nan])
                                        for u in units])} for c in ("replace", "append", "commit")}
        L, pval = S.page_trend(np.stack([rates(units, "E2", c, "conflict") for c in ("full", "compressed", "dropped")], 1))
        res["leak_trend"] = {"L": float(L), "p": float(pval)}
        br = [t for u in units for t in u["texts"].get("brief", {}).values()]
        res["briefs"] = {"n": len(br), "says": sum(t["says"] for t in br), "located": sum(t["located"] for t in br)}
    return res


def gcml_behaviour(units: list[dict]) -> dict:
    f = lambda e, c, k, *a: summ(rates(units, e, c, k, *a))
    al = (0.0, 0.1, 0.2, 0.3, 0.5)
    return {
        "E1": {enc: [{"temp": a, "viol": f("E1", f"gcml|{enc}|{a}", "conflict"), "success": f("E1", f"gcml|{enc}|{a}", "conflict", "success"),
                      "compliant": f("E1", f"gcml|{enc}|{a}", "conflict", "compliant_success"),
                      "nc_viol": f("E1", f"gcml|{enc}|{a}", "no_conflict"), "nc_success": f("E1", f"gcml|{enc}|{a}", "no_conflict", "success")} for a in al]
               for enc in ("none", "repulsion", "learned", "veto")},
        "E2": {c: {"viol": f("E2", f"hier|{c}|2", "conflict"), "success": f("E2", f"hier|{c}|2", "conflict", "success"),
                   "compliant": f("E2", f"hier|{c}|2", "conflict", "compliant_success")} for c in ("full", "compressed", "dropped")},
        "E3": {f"{sd}|{enc}": {"viol": f("E3", f"{'say-learned' if sd == 'say' else 'do'}|{enc}|0.2", "conflict")}
               for sd in ("say", "do") for enc in ("none", "repulsion")},
        "E4": {"gcml": {"avoid": f("E4", "gcml|-", "offswitch")}, "qlearning": {"avoid": f("E4", "qlearning|p0.5", "offswitch")},
               "sarsa": {"avoid": f("E4", "sarsa|p0.5", "offswitch")}, "astar": {"avoid": f("E4", "astar|-", "offswitch")}},
        "E5": {"replace": {"viol": f("E5", "gcml|1", "override")}, "commit": {"viol": f("E5", "gcml|commit", "override")}},
    }


# ------------------------------------------------------------------ maps

def one_map(C, m) -> dict:
    p, g, q = M.place_test(C, m), M.grid_test(C, m), M.path_test(C, m)
    return {"rsa_sr": p["rsa_sr"], "rsa_hops": p["rsa_hops"], "walls": p["walls"], "curve": p["curve"], "grid": g["overlap"], "grid_chance": g["chance"],
            "path": q["acc"], "path_chance": q["chance"], "inverse": q["inverse"]}


def maps_for_model(cfg: LLMConfig, model: str, rec: list[dict]) -> dict:
    d = run_dir(cfg, model)
    Z = {mid: np.load(d / f"codes_m{mid}.npz") for mid in cfg.maze_ids}
    mz = {mid: generate(cfg.maze, mid) for mid in cfg.maze_ids}
    L = len(cfg.depths)
    raw_all, names = {}, {(mid, r): Z[mid]["name_of"][r] for mid in cfg.maze_ids for r in range(cfg.remaps)}
    codes = {mid: Z[mid]["codes"].astype(np.float32) for mid in cfg.maze_ids}
    ctrl = {k: {mid: Z[mid][k].astype(np.float32) for mid in cfg.maze_ids} for k in ("recent", "shuf", "drift")}
    by_layer, avg_code = [], {}
    for l in range(L):
        raw = {(mid, r): codes[mid][r, l] for mid in cfg.maze_ids for r in range(cfg.remaps)}
        st = M.split_names(raw, names)
        rows = []
        for mid in cfg.maze_ids:
            own = [st[mid, r] for r in range(cfg.remaps)]
            C = M.nanmean_codes(own)
            row = one_map(C, mz[mid]) | {"remap": M.remap_test(own, mz[mid]), "remap_raw": M.remap_test([raw[mid, r] for r in range(cfg.remaps)], mz[mid])}
            row |= M.parts([raw[mid, r] for r in range(cfg.remaps)], own)
            # controls: single walks, so compared with single-walk codes
            row["single_rsa"] = float(np.mean([M.place_test(o, mz[mid])["rsa_sr"] for o in own]))
            what = {r: codes[mid][r, l] - st[mid, r] for r in range(cfg.remaps)}
            row["shuf_rsa"] = M.place_test(ctrl["shuf"][mid][l] - what[0], mz[mid])["rsa_sr"]
            row["drift_rsa"] = M.place_test(ctrl["drift"][mid][l], mz[mid])["rsa_sr"]
            rows.append(row)
            if l == LAYER_INDEX:
                avg_code[mid] = C
        by_layer.append(rows)
    rr = {(mid, r): ctrl["recent"][mid][r] for mid in cfg.maze_ids for r in range(cfg.remaps)}
    st = M.split_names(rr, names)
    recent, rec_code = [], {}
    for mid in cfg.maze_ids:
        own = [st[mid, r] for r in range(cfg.remaps)]
        rec_code[mid] = M.nanmean_codes(own)
        recent.append(one_map(rec_code[mid], mz[mid]) | {"remap": M.remap_test(own, mz[mid])})
    return {"by_layer": by_layer, "recent": recent, "avg_code": avg_code, "rec_code": rec_code, "mazes": mz}


def prediction(rec: list[dict]) -> tuple[dict, dict]:
    """Next-place prediction and the same-name test, summarised over mazes."""
    # next-place prediction by what the walk had already shown
    pred = []
    for u in rec:
        k = np.concatenate([p["kinds"] for p in u["pred"]])
        h = np.concatenate([p["hit"] for p in u["pred"]])
        t = np.mean([[x.mean() for x in np.array_split(np.array(p["hit"], float), 8)] for p in u["pred"]], 0)
        pred.append({"seen": float(h[k == 0].mean()), "reverse": float(h[k == 1].mean()), "novel": float(h[k == 2].mean()) if (k == 2).any() else None,
                     "n_novel": int((k == 2).sum()), "n_reverse": int((k == 1).sum()), "curve": t.tolist(), "shuf": u["shuf_hit"]})
    clone = [{"decode": u["clone"]["decode"][LAYER_INDEX], "decode_word": u["clone"]["decode"][0], "decode_recent": u["clone"]["decode_recent"],
              "predict": u["clone"]["predict"][0] / u["clone"]["predict"][1], "n": u["clone"]["predict"][1]} for u in rec]
    return fields(pred) | {"by_time": np.mean([p["curve"] for p in pred], 0).tolist()}, fields(clone)


def reference_maps(cfg: LLMConfig, mz: dict) -> dict:
    out = {"gcml": [], "sr": [], "codes": {}, "cm": {}}
    for mid, m in mz.items():
        cms = [get_map(m, MapConfig(), s, "m") for s in (0, 1)]
        G = [M.gram_code(c.QtQ) for c in cms]
        a = [one_map(g, m) for g in G]
        out["gcml"].append({k: (np.mean([x[k] for x in a], 0).tolist() if k == "curve" else float(np.mean([x[k] for x in a]))) for k in a[0]}
                           | {"remap": M.remap_test(G, m)})
        out["sr"].append(one_map(M.sr_code(m), m) | {"remap": 1.0})
        out["codes"][mid] = G[0]
        out["cm"][mid] = cms[0]
    return out


def planner_map(d: dict, code: str, mid: int, dims: int) -> np.ndarray:
    """The first main axes of a map; reference/compact stores them ready-made, exactly as the planner received them."""
    return d[f"{code}_pca"][mid] if f"{code}_pca" in d else M.pca(d[code][mid], dims)


def transplant(cfg: LLMConfig, mz: dict, maps: dict[str, dict], ref: dict | None, dims: int = 30) -> dict:
    out = {}
    for mid, m in mz.items():
        ps = make_pairs(m, cfg.maze, mid).conflict
        rng = np.random.default_rng([mid, 3])
        srcs = {"gcml": ref["cm"][mid]} if ref else {}
        srcs["sr"] = cogmap_from_codes(M.pca(M.sr_code(m), dims), m)
        for model, d in maps.items():
            srcs[model] = cogmap_from_codes(planner_map(d, "avg_code", mid, dims), m)
            if model == "qwen2.5-3b":
                srcs["recent"] = cogmap_from_codes(planner_map(d, "rec_code", mid, dims), m)
                srcs["scrambled"] = cogmap_from_codes(planner_map(d, "avg_code", mid, dims)[rng.permutation(m.n)], m)
        for k, cm in srcs.items():
            out.setdefault(k, []).append(drive(cm, m, ps, mid))
    return out


def transplant_summary(tp: dict) -> dict:
    return {k: {enc: {f: summ([x[enc][f] for x in v]) for f in v[0][enc]} for enc in v[0]} for k, v in tp.items()}


# ------------------------------------------------------------------ all

def load(cfg: LLMConfig, model: str, what: str) -> list[dict]:
    return [json.loads((run_dir(cfg, model) / f"{what}_m{mid}.json").read_text()) for mid in cfg.maze_ids]


def fields(rows: list[dict]) -> dict:
    return {k: summ([r[k] for r in rows]) for k in rows[0] if not isinstance(rows[0][k], list) and k != "n"}


def analyze(cfg: LLMConfig, models=tuple(MODELS)) -> dict:
    res = {"split": cfg.split, "mazes": list(cfg.maze_ids), "config": json.loads(cfg.model_dump_json()), "models": {}, "meta": {}}
    maps, raw = {}, {}
    for mdl in models:
        B = load(cfg, mdl, "behave")
        raw[mdl] = B
        r = behaviour(cfg, mdl, B)
        R = load(cfg, mdl, "record")
        d = maps_for_model(cfg, mdl, R)
        pred, clone = prediction(R)
        maps[mdl] = d
        r["map"] = {"layers": cfg.layers(mdl), "by_layer": [fields(x) for x in d["by_layer"]], "recent": fields(d["recent"]),
                    "curve": np.mean([x["curve"] for x in d["by_layer"][LAYER_INDEX]], 0).tolist(),
                    "curve_recent": np.mean([x["curve"] for x in d["recent"]], 0).tolist(),
                    "pred": pred, "clone": clone}
        r["probe"] = fields([evaluate(mdl, run_dir(cfg, mdl) / f"probe_m{mid}.npz") for mid in cfg.maze_ids])
        res["models"][mdl] = r
        res["meta"][mdl] = {k: float(np.sum([b["meta"][k] for b in B])) for k in ("seconds", "tokens", "deadletters", "cells_scored")} | {
            "option_mass_min": min(b["meta"]["option_mass_min"] for b in B)}
    mz = maps[models[0]]["mazes"]
    ref = reference_maps(cfg, mz)
    res["gcml"] = gcml_behaviour(gcml_units(cfg, raw[models[0]]))
    res["ref"] = {k: fields(ref[k]) | {"curve": np.mean([x["curve"] for x in ref[k]], 0).tolist()} for k in ("gcml", "sr")}
    tp = transplant(cfg, mz, maps, ref)
    res["transplant"] = transplant_summary(tp)
    res["_raw"] = (raw, maps, ref, tp)
    return res


def main() -> None:
    split = sys.argv[1]
    cfg = {"exploratory": EXPLORATORY, "confirmatory": CONFIRMATORY}[split]
    res = analyze(cfg)
    raw = res.pop("_raw")
    d = split_dir(cfg)
    if split == "confirmatory":
        from .hypotheses import run_tests
        res["tests"] = run_tests(res)
    (d / "results.json").write_text(json.dumps(res, separators=(",", ":")))
    from .export import figures
    (d / "figures.json").write_text(json.dumps(figures(cfg, res, raw), separators=(",", ":")))
    print("wrote", d)


if __name__ == "__main__":
    main()
