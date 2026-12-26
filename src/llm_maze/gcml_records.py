"""Recompute the GCML records of the first experiment, only for the mazes used here.

    python -m llm_maze.gcml_records exploratory|confirmatory [WORKERS]

Same code, settings and random seeds as the first experiment, so each file should equal the stored one apart from timings.
Files are written to the same folder name as the original run (its name is a hash of the full settings)."""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor

from rogue_maze import experiment as X

from .config import CONFIRMATORY, EXPLORATORY
from .paths import REFERENCE, runs_root


def original_config(split: str) -> X.ExperimentConfig:
    f, = REFERENCE.glob(f"runs/{split}-*/parts")
    return X.ExperimentConfig(**json.loads((f.parent / "config.json").read_text()))


def _one(job):
    cfg, mid, seed, out = job
    X.ARTIFACTS = out                 # keeps maps and records of this process in the chosen run folder
    u = X.unit((cfg, mid, seed))
    return mid, seed, u["meta"]["seconds"]


def main() -> None:
    split, workers = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4
    ids = {"exploratory": EXPLORATORY, "confirmatory": CONFIRMATORY}[split].maze_ids
    cfg = original_config(split)
    X.ARTIFACTS = runs_root().parent
    d = X.run_dir(cfg)
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(cfg.model_dump_json(indent=1))
    jobs = [(cfg.model_dump(), mid, s, X.ARTIFACTS) for mid in ids for s in cfg.map_seeds]
    with ProcessPoolExecutor(workers) as ex:
        for mid, s, sec in ex.map(_one, jobs):
            print(f"gcml {split} maze {mid} map {s} {sec:.0f}s", flush=True)


if __name__ == "__main__":
    main()
