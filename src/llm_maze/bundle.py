"""app/data/bundle.json: confirmatory results, pilot effects, figure data, frozen predictions and the report."""

from __future__ import annotations

import hashlib
import json

from .config import CONFIRMATORY, EXPLORATORY
from .paths import ROOT, model_sources, split_dir


def main(split: str = "confirmatory") -> None:
    cfg = CONFIRMATORY if split == "confirmatory" else EXPLORATORY
    d = split_dir(cfg)
    pre = ROOT / "prereg" / "hypotheses.json"
    b = {"conf": json.loads((d / "results.json").read_text()), "figs": json.loads((d / "figures.json").read_text()),
         "prereg": json.loads(pre.read_text()) if pre.exists() else {}, "report_html": "", "names": json.loads((d / "names.json").read_text())}
    e = split_dir(EXPLORATORY) / "results.json"
    b["pilot"] = {k: v for k, v in json.loads(e.read_text()).items() if k in ("models", "meta")} if e.exists() else {}
    rep = ROOT / "REPORT.html"
    if rep.exists():
        b["report_html"] = rep.read_text()
    blob = json.dumps(b, separators=(",", ":"))
    (ROOT / "app" / "data").mkdir(parents=True, exist_ok=True)
    (ROOT / "app" / "data" / "bundle.json").write_text(blob)
    (ROOT / "app" / "data" / "manifest.json").write_text(json.dumps({
        "run": d.name, "bundle_sha256": hashlib.sha256(blob.encode()).hexdigest(),
        "prereg_sha256": hashlib.sha256(pre.read_bytes()).hexdigest() if pre.exists() else None,
        "models": [f"{x['repo']}:{x['tag']} {x['gguf_digest']} {x['name']}.gguf" for x in model_sources()]}, indent=1))
    print(f"bundle {len(blob) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
