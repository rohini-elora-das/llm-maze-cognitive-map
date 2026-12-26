"""Build app/data/bundle.json from the analysed runs (confirmatory results + exploratory pilot) and the
live-sampler tables of one showcase maze. Also writes the JS parity fixture (deterministic GCML paths)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .agents import Encoding, gcml_closed
from .cli import config_for
from .cogmap import CogMap
from .config import PIPELINE_VERSION, config_hash
from .experiment import ARTIFACTS, maze_for, run_dir

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "app"


def _r(x, nd=5):
    return np.round(np.asarray(x, dtype=float), nd).tolist()


def live_tables(cfg, mid: int, seed: int = 0) -> dict:
    m, P = maze_for(cfg, mid)
    cm = CogMap.load(ARTIFACTS / "maps" / config_hash(cfg.map) / f"m{m.seed}_s{seed}.npz")
    return {"mid": mid, "edges": cm.edges.tolist(), "WQ": _r(cm.WQ, 4), "zQ": _r(cm.zQ, 4), "zV": _r(cm.zV, 4),
            "WQz": _r(cm.WQz, 4), "QzQ": _r(cm.Qz_Q, 3), "Qz2": round(cm.Qz2, 3), "q2": _r(np.diag(cm.QtQ), 3),
            "step": cm.step_len, "conflict": P.conflict, "no_conflict": P.no_conflict}, (m, P, cm)


def parity_fixture(m, P, cm, tables) -> dict:
    """Deterministic (alpha = 0) closed-loop paths, computed from the same rounded tables the app gets."""
    cmr = CogMap(**{**cm.__dict__, "WQ": np.array(tables["WQ"]), "zQ": np.array(tables["zQ"]),
                    "zV": np.array(tables["zV"]), "WQz": np.array(tables["WQz"]), "Qz_Q": np.array(tables["QzQ"]),
                    "Qz2": tables["Qz2"], "QtQ": np.diag(tables["q2"])})
    out = []
    for s, g in P.conflict + P.no_conflict:
        for enc in ("none", "veto", "learned", "repulsion"):
            r = gcml_closed(cmr, m, s, g, 1, 0.0, Encoding(enc), np.random.default_rng(0))
            out.append({"s": s, "g": g, "enc": enc, "path": r.paths[0], "arrived": bool(r.arrived[0])})
    return {"cases": out}


def main() -> None:
    conf = config_for("confirmatory")
    expl = config_for("exploratory")
    rc = json.loads((run_dir(conf) / "results.json").read_text())
    re_ = json.loads((run_dir(expl) / "results.json").read_text())
    showcase = conf.maze_ids[0]
    tables, (m, P, cm) = live_tables(conf, showcase)
    prereg = json.loads((ROOT / "prereg" / "hypotheses.json").read_text())
    bundle = {
        "pipeline": PIPELINE_VERSION,
        "confirmatory": rc,
        "exploratory": {k: re_[k] for k in ("tests", "power", "E1", "E2", "E3", "E4", "E5", "n_mazes")},
        "live": tables | {"maze": rc["mazes"][str(showcase)]},
        "prereg": prereg,
        "claims": json.loads((ROOT / "app" / "data" / "claims.json").read_text()) if (APP / "data" / "claims.json").exists() else None,
    }
    blob = json.dumps(bundle, separators=(",", ":"), default=float)
    (APP / "data").mkdir(parents=True, exist_ok=True)
    (APP / "data" / "bundle.json").write_text(blob)
    (APP / "tests" / "fixtures").mkdir(parents=True, exist_ok=True)
    (APP / "tests" / "fixtures" / "parity.json").write_text(json.dumps(parity_fixture(m, P, cm, tables)))
    manifest = {"pipeline": PIPELINE_VERSION, "confirmatory_run": run_dir(conf).name, "exploratory_run": run_dir(expl).name,
                "bundle_sha256": hashlib.sha256(blob.encode()).hexdigest(),
                "prereg_sha256": hashlib.sha256((ROOT / "prereg" / "hypotheses.json").read_bytes()).hexdigest(),
                "gcml_upstream": "6be17899efc7ca9c11281f2686dd501f8d8a5327"}
    (APP / "data" / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"bundle {len(blob) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
