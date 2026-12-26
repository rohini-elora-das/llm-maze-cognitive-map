"""Run one model on one test maze from scratch and compare every record with the stored one.

    python scripts/check_model.py llama-3.2-1b 1000 [record|behave]

Works in a temporary folder with no cached scores, so nothing from an earlier run can be reused."""
import json
import sys
import tempfile
import time
from pathlib import Path

from llm_maze import behave, compare
from llm_maze.config import CONFIRMATORY as CFG, FULL_MODELS, MODELS
from llm_maze.engine import Engine
from llm_maze.paths import REFERENCE, run_dir
from llm_maze.probe import load_probe
from llm_maze.record import record_maze

model, mid = sys.argv[1], int(sys.argv[2])
assert model in MODELS and mid in CFG.maze_ids
ref = REFERENCE / "runs" / run_dir(CFG, model).relative_to(run_dir(CFG, model).parents[1])
names = json.loads((ref.parent / "names.json").read_text())
engine, bad = Engine(model), 0
with tempfile.TemporaryDirectory() as tmp:
    behave.TABLES = Path(tmp) / "tables"
    for what in sys.argv[3:] or ("record", "behave"):
        t = time.time()
        new = record_maze(engine, CFG, mid, names, Path(tmp)) if what == "record" else behave.run_maze(
            engine, CFG, mid, load_probe(model), Path(tmp), model in FULL_MODELS)
        old = json.loads((ref / f"{what}_m{mid}.json").read_text())
        c = compare.compare(json.loads(json.dumps(new)), old)
        worst = sorted(c["diff"].items(), key=lambda x: -x[1])[:5]
        bad += len(c["diff"]) + len(c["missing"])
        print(f"{model} maze {mid} {what}: {c['n']} stored values, {len(c['diff'])} differ, {len(c['missing'])} missing, {time.time() - t:.0f}s", worst or "", flush=True)
print("identical to the original run" if not bad else "not identical: expected on a different processor or library version, see README")
