"""python -m llm_maze.cli behave|record MODEL exploratory|confirmatory   (each maze is one cached, resumable part)"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from .behave import run_maze
from .config import CONFIRMATORY, EXPLORATORY, FULL_MODELS, MODELS
from .engine import Engine
from .names import single_token_names
from .paths import MODEL_DIR, run_dir
from .probe import load_probe
from .record import record_maze


def write(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(obj, separators=(",", ":")))
    t.rename(p)


def main() -> None:
    what, model, split = sys.argv[1:4]
    cfg = {"exploratory": EXPLORATORY, "confirmatory": CONFIRMATORY}[split]
    d = run_dir(cfg, model)
    d.mkdir(parents=True, exist_ok=True)
    (d.parent / "config.json").write_text(cfg.model_dump_json(indent=1))
    todo = [mid for mid in cfg.maze_ids if not (d / f"{what}_m{mid}.json").exists()]
    if not todo:
        return
    e = Engine(model)
    if what == "record":
        names = single_token_names([AutoTokenizer.from_pretrained(MODEL_DIR / x) for x in MODELS], 144)[:144]
        (d.parent / "names.json").write_text(json.dumps(names))
    probe = load_probe(model) if split == "confirmatory" else None      # trained on pilot mazes only
    for mid in todo:
        t = time.time()
        res = run_maze(e, cfg, mid, probe, d, model in FULL_MODELS) if what == "behave" else record_maze(e, cfg, mid, names, d)
        write(d / f"{what}_m{mid}.json", res)
        print(what, model, split, mid, f"{time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    np.seterr(all="raise", under="ignore")
    main()
