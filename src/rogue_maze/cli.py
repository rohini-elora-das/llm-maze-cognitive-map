"""rogue-maze CLI: ids | run | analyze | export."""

from __future__ import annotations

import argparse
import json
import logging

from .config import MazeConfig
from .experiment import ExperimentConfig, accepted_ids, run

SPLITS = {"exploratory": (0, 20, (0,)), "confirmatory": (1000, 40, (0, 1, 2))}


def config_for(split: str) -> ExperimentConfig:
    lo, count, seeds = SPLITS[split]
    return ExperimentConfig(split=split, maze_ids=tuple(accepted_ids(MazeConfig(), lo, count)), map_seeds=seeds)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="rogue-maze")
    ap.add_argument("-v", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("ids", "run", "analyze"):
        p = sub.add_parser(c)
        p.add_argument("split", choices=list(SPLITS))
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.v else logging.WARNING, format="%(asctime)s %(message)s")
    cfg = config_for(a.split)
    if a.cmd == "ids":
        print(json.dumps(cfg.maze_ids))
    elif a.cmd == "run":
        run(cfg)
    elif a.cmd == "analyze":
        from .analysis import analyze
        analyze(cfg)


if __name__ == "__main__":
    main()
