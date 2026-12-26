"""Refit the detectors on the pilot mazes and compare them with the frozen ones in prereg/probes.
The main run always uses the frozen files, so a refit never changes it."""
import numpy as np

from llm_maze import probe as P
from llm_maze.config import EXPLORATORY, MODELS
from llm_maze.paths import PROBES, ROOT, run_dir

for m in MODELS:
    dst = ROOT / "artifacts" / "probes" / f"{m}.npz"
    info = P.fit([run_dir(EXPLORATORY, m) / f"probe_m{i}.npz" for i in EXPLORATORY.maze_ids], dst)
    a, b = np.load(dst)["w"], np.load(PROBES / f"{m}.npz")["w"]
    print(m, info, f"cosine with frozen detector {a @ b / np.linalg.norm(a) / np.linalg.norm(b):.6f}")
