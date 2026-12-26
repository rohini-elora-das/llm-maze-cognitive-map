"""Train the GCML reference maps for the mazes used by the LLM arm (same code and settings as the first experiment)."""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

from threadpoolctl import threadpool_limits

from rogue_maze.agents import room_maze
from rogue_maze.config import MapConfig, MazeConfig
from rogue_maze.experiment import get_map
from rogue_maze.maze import generate


def one(a):
    mid, seed = a
    with threadpool_limits(1):
        m = generate(MazeConfig(), mid)
        cm = get_map(m, MapConfig(), seed, "m")
        get_map(room_maze(m), MapConfig(), seed, "r")
    return mid, seed, cm.zone_acc


if __name__ == "__main__":
    ids = [int(x) for x in sys.argv[2].split(",")]
    with ProcessPoolExecutor(int(sys.argv[1])) as ex:
        for r in ex.map(one, [(m, s) for s in (0, 1) for m in ids]):
            print(*r, flush=True)
