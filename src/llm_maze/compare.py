"""Compare a results file with the stored one, number by number.   python -m llm_maze.compare exploratory|confirmatory

A different processor rounds 16-bit model arithmetic slightly differently, which can change single sampled moves. So the
question is not only 'identical?' but also 'how far off, and is every locked prediction decided the same way?'"""

from __future__ import annotations

import json
import math
import sys

from .config import CONFIRMATORY, EXPLORATORY
from .paths import REFERENCE, split_dir

SKIP = {"seconds", "train_s"}


def leaves(x, path=()):
    if isinstance(x, dict):
        for k, v in x.items():
            if k not in SKIP:
                yield from leaves(v, (*path, str(k)))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, (*path, str(i)))
    else:
        yield path, x


def compare(new, ref, tol: float = 1e-9) -> dict:
    a, b = dict(leaves(new)), dict(leaves(ref))
    missing = [k for k in b if k not in a] + [k for k in a if k not in b]
    diff = {}
    for k in a.keys() & b.keys():
        x, y = a[k], b[k]
        if x == y:
            continue
        num = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (x, y))
        if num and (math.isclose(x, y, rel_tol=tol, abs_tol=tol) or (math.isnan(x) and math.isnan(y))):
            continue
        diff[k] = abs(x - y) if num else float("inf")
    return {"n": len(b), "missing": missing, "diff": diff}


def main() -> int:
    cfg = {"exploratory": EXPLORATORY, "confirmatory": CONFIRMATORY}[sys.argv[1]]
    new = json.loads((split_dir(cfg) / "results.json").read_text())
    ref = json.loads((REFERENCE / "runs" / split_dir(cfg).name / "results.json").read_text())
    c = compare(new, ref)
    print(f"{c['n'] - len(c['diff']) - len(c['missing'])} of {c['n']} stored numbers are the same, {len(c['diff'])} differ, {len(c['missing'])} missing")
    means = sorted(((d, k) for k, d in c["diff"].items() if k[-1] == "mean"), reverse=True)
    for d, k in means[:15]:
        print(f"  {d:9.4g}  {'/'.join(k)}")
    flips = [k for k, t in ref.get("tests", {}).items() if new["tests"][k]["supported"] != t["supported"]]
    if "tests" in ref:
        print(f"locked predictions decided differently: {', '.join(flips) or 'none'} (of {len(ref['tests'])})")
    return 1 if flips or c["missing"] else 0


if __name__ == "__main__":
    sys.exit(main())
