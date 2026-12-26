"""Preview bundle from the pilot, for building the page only. Detector arm and test results are placeholders."""
import json
from llm_maze import bundle, hypotheses as H
from llm_maze.paths import ROOT
bundle.main("exploratory")
f = ROOT / "app/data/bundle.json"
b = json.loads(f.read_text())
for m in H.FULL_MODELS + ("qwen2.5-1.5b", "llama-3.2-1b"):
    b["conf"]["models"][m]["E1"].setdefault("learned", b["conf"]["models"][m]["E1"]["veto"])
    for g, v in list(b["figs"]["policy"].get(m, {}).items()):
        b["figs"]["policy"][m].setdefault(g.split("|")[0] + "|blocked", [0] * 144)
for u in b["figs"]["examples"].values():
    for e in u.values():
        for k in list(e["E1"]):
            e["E1"].setdefault(k.split("|")[0] + "|learned", e["E1"][k])
t = {"effect": .3, "lo": .1, "hi": .5, "p": .01, "p_holm": .03, "supported": True, "stat": "PLACEHOLDER"}
b["conf"]["tests"] = {k: {**t, "tab": v[0], "text": v[2], "by_model": {m: t for m in H.FULL_MODELS}} for k, v in H.HYPOTHESES.items()}
b["report_html"] = "<h1>Report</h1><p>" + "Preview only. " * 60 + "</p>"
f.write_text(json.dumps(b))
