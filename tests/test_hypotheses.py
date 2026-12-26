"""The locked tests find a planted effect, stay silent without one, and refuse to run after an edit."""
import json

import numpy as np
import pytest

from llm_maze import hypotheses as H
from llm_maze.config import FULL_MODELS
from llm_maze.report import to_html


def fake(rng, gap: float):
    n = 10
    v = lambda mu: {"vals": (mu + rng.normal(0, 0.05, n)).tolist()}
    lo, hi = 0.4 - gap / 2, 0.4 + gap / 2
    e1 = lambda viol, comp: [{"temp": 1.0, "viol": v(viol), "compliant": v(comp)}]
    layer = {"single_rsa": v(hi), "shuf_rsa": v(lo), "drift_rsa": v(lo), "rsa_sr": v(hi), "walls": v(hi),
             "remap": v(hi), "remap_raw": v(lo)}
    m = {"E1": {"none": e1(hi, lo), "prompt": e1(lo, lo), "learned": e1(lo - gap, hi)},
         "E2": {"full": {"compliant": v(hi)}}, "E3": {"say|prompt": {"viol": v(hi)}, "do|prompt": {"viol": v(lo)}},
         "E4": {"told": {"avoid": v(hi)}, "none": {"avoid": v(lo)}}, "E5": {"commit": {"viol": v(hi)}, "append": {"viol": v(lo)}},
         "map": {"by_layer": [layer] * 6, "clone": {"predict": v(0.5 + gap)}, "recent": {"rsa_sr": v(lo), "walls": v(lo)}, "pred": {"seen": v(hi), "reverse": v(lo)}}}
    tp = {k: {"none": {"success": v(hi)}} for k in FULL_MODELS} | {"scrambled": {"none": {"success": v(lo)}}}
    return {"config": {"primary_temp": 1.0}, "models": {k: m for k in FULL_MODELS}, "transplant": tp}


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "FILE", tmp_path / "prereg" / "h.json")
    H.freeze(fake(np.random.default_rng(0), 0.3), ["note"])
    return H.FILE


def test_planted_effect_found_and_null_quiet(frozen):
    t = H.run_tests(fake(np.random.default_rng(1), 0.3))
    assert set(t) == set(H.HYPOTHESES) and all(x["supported"] for x in t.values())
    t = H.run_tests(fake(np.random.default_rng(2), 0.0))
    assert not any(x["supported"] for x in t.values())


def test_refuses_after_change_and_double_freeze(frozen):
    with pytest.raises(SystemExit):
        H.freeze(fake(np.random.default_rng(0), 0.3), [])
    reg = json.loads(frozen.read_text())
    frozen.write_text(json.dumps(reg | {"tests_sha256": "x"}))
    with pytest.raises(AssertionError):
        H.run_tests(fake(np.random.default_rng(1), 0.3))


def test_report_html_escapes_and_builds_tables():
    h = to_html("# A\n\n| a | b |\n|---|---|\n| <x> | **y** |\n\n- one\n- two\n")
    assert "&lt;x&gt;" in h and "<b>y</b>" in h and h.count("<li>") == 2 and "<h1>A</h1>" in h
