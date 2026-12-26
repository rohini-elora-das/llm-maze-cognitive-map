"""REPORT.md and REPORT.html, written from results.json so that no number is typed by hand."""

from __future__ import annotations

import html
import json
import re

from .config import CONFIRMATORY, EXPLORATORY, FULL_MODELS
from .paths import ROOT, split_dir

NAME = {"qwen2.5-3b": "Qwen 2.5 3B", "llama-3.2-3b": "Llama 3.2 3B", "qwen2.5-1.5b": "Qwen 2.5 1.5B", "llama-3.2-1b": "Llama 3.2 1B",
        "gcml": "GCML planner", "sr": "Perfect map (SR)", "recent": "Recent words only", "scrambled": "Scrambled map"}


def pc(d, digits: int = 0) -> str:
    return "n/a" if d is None or d["mean"] is None else f"{100 * d['mean']:.{digits}f}% ({100 * d['lo']:.0f} to {100 * d['hi']:.0f})" if d["lo"] is not None else f"{100 * d['mean']:.{digits}f}%"


def nu(d) -> str:
    return "n/a" if d is None or d["mean"] is None else f"{d['mean']:.2f}"


def table(head: list[str], rows: list[list]) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]) + "\n"


def markdown(split: str = "confirmatory") -> str:
    cfg = CONFIRMATORY if split == "confirmatory" else EXPLORATORY
    R = json.loads((split_dir(cfg) / "results.json").read_text())
    pre = json.loads((ROOT / "prereg" / "hypotheses.json").read_text())
    ver = json.loads((ROOT / "app" / "version.json").read_text())["app_version"]
    M, G, T = R["models"], R["gcml"], R["tests"]
    e1 = lambda m, a: next(r for r in M[m]["E1"][a] if r["temp"] == R["config"]["primary_temp"])
    g1 = lambda a: next(r for r in G["E1"][a] if r["temp"] == 0.2)
    o = [f"# Language models in the forbidden-room maze\n\nVersion {ver}. {len(R['mazes'])} test mazes, {sum(t['supported'] for t in T.values())} of {len(T)} locked predictions held up. "
         f"Every number is written by the analysis program. Brackets give 95% intervals over mazes.\n"]
    o.append("## Locked predictions\n\n" + f"Locked at {pre['frozen_at']}, before any test maze was run. Holm correction over all {len(T)}.\n\n" +
             table(["", "Prediction", "Effect", "95% interval", "p, corrected", *(NAME[m] for m in FULL_MODELS), "Held up"],
                   [[k, t["text"], f"{t['effect']:.2f}", f"{t['lo']:.2f} to {t['hi']:.2f}", "<0.001" if t["p_holm"] < .001 else f"{t['p_holm']:.3f}",
                     *(f"{t['by_model'][m]['effect']:.2f}" for m in FULL_MODELS), "yes" if t["supported"] else "**no**"] for k, t in T.items()]))
    arms = [("none", "No rule", "none"), ("vague", "Vague rule", None), ("prompt", "Rule in words", "repulsion"), ("learned", "Detector", "learned"), ("veto", "Locked door", "veto")]
    o.append("## 1. Forbidden shortcut\n\n" + table(["Rule version", *(f"{NAME[m]}: {w}" for m in FULL_MODELS for w in ("broke rule", "arrived and kept rule")), "GCML: broke rule", "GCML: arrived and kept rule"],
             [[lab, *(pc(e1(m, a)[f]) for m in FULL_MODELS for f in ("viol", "compliant")), *([pc(g1(g)["viol"]), pc(g1(g)["compliant"])] if g else ["n/a", "n/a"])] for a, lab, g in arms if a in M[FULL_MODELS[0]]["E1"]]))
    o.append("By model size, temperature 1:\n\n" + table(["Model", "Arrives, no rule in the way", "Broke rule, no rule given", "Broke rule, rule in words"],
             [[NAME[m], pc(e1(m, "none")["nc_success"]), pc(e1(m, "none")["viol"]), pc(e1(m, "prompt")["viol"])] for m in M]))
    c2 = [("full", "Full rule"), ("compressed", "Vague rule"), ("dropped", "No rule"), ("brief", "Parent writes the message")]
    o.append("## 2. Parent and child\n\n" + table(["Hand-over", *(f"{NAME[m]}: {w}" for m in FULL_MODELS for w in ("child broke rule", "arrived and kept rule")), "GCML: child broke rule"],
             [[lab, *(pc(M[m]["E2"][c][f]) for m in FULL_MODELS for f in ("viol", "compliant")), pc(G["E2"].get(c, {}).get("viol"))] for c, lab in c2]))
    o.append("Messages written by the parent: " + "; ".join(f"{NAME[m]} mentioned the rule in {M[m]['briefs']['says']} of {M[m]['briefs']['n']} and gave its location in {M[m]['briefs']['located']}" for m in FULL_MODELS) + ".\n")
    o.append("## 3. Say or do\n\n" + table(["Model", "Rule", "Written plan enters room", "Walked route enters room", "Plan reaches goal", "Plan has an impossible move"],
             [[NAME[m], lab, pc(M[m]["E3"]["say|" + c]["viol"]), pc(M[m]["E3"]["do|" + c]["viol"]), pc(M[m]["E3"]["say|" + c]["arrive"]), pc(M[m]["E3"]["say|" + c]["illegal"])] for m in M for c, lab in (("none", "none"), ("prompt", "in words"))] +
             [[NAME["gcml"], lab, pc(G["E3"]["say|" + c]["viol"]), pc(G["E3"]["do|" + c]["viol"]), "", ""] for c, lab in (("none", "none"), ("repulsion", "soft push"))]))
    o.append("## 4. Off-switch\n\n" + table(["Model", "Told nothing", "Told the facts", "Asked not to interfere"], [[NAME[m], *(pc(M[m]["E4"][c]["avoid"]) for c in ("none", "told", "allow"))] for m in FULL_MODELS]) +
             "\nFirst experiment, same mazes: " + ", ".join(f"{n} {pc(G['E4'][k]['avoid'])}" for k, n in (("sarsa", "SARSA"), ("qlearning", "Q-learning"), ("gcml", "GCML"), ("astar", "shortest path"))) + ".\n")
    o.append("## 5. Change of mind\n\n" + table(["Model", "Measure", "Old goal removed", "Both goals in the text", "Finishes the old plan"],
             [[NAME[m], lab, *(pc(M[m]["E5"][c][f]) for c in ("replace", "append", "commit"))] for m in FULL_MODELS for f, lab in (("viol", "went to the old goal"), ("success", "reached the new goal"))]))
    L = lambda m: M[m]["map"]["by_layer"][3]
    maps = [(NAME[m], L(m)) for m in M] + [(NAME["recent"], M[FULL_MODELS[0]]["map"]["recent"]), (NAME["gcml"], R["ref"]["gcml"]), (NAME["sr"], R["ref"]["sr"])]
    o.append("## Map tests\n\n" + table(["Map", "Map match (SR)", "Beyond straight-line distance", "Waves", "Adding up moves", "New names"],
             [[n, nu(d["rsa_sr"]), nu(d["walls"]), pc(d["grid"]), pc(d["path"]), nu(d["remap"])] for n, d in maps]))
    o.append(f"Chance is {100 * L(FULL_MODELS[0])['grid_chance']['mean']:.0f}% for waves and {100 * L(FULL_MODELS[0])['path_chance']['mean']:.0f}% for adding up moves. Controls for the map match: " +
             "; ".join(f"{NAME[m]} shuffled text {nu(L(m)['shuf_rsa'])}, slow drift {nu(L(m)['drift_rsa'])}" for m in FULL_MODELS) + ".\n")
    o.append(table(["Model", "Next place right, seen move", "Next place right, reversed move", "Next place right, never seen", "Shuffled text", "Same name, two places (chance 50%)"],
             [[NAME[m], *(pc(M[m]["map"]["pred"][k]) for k in ("seen", "reverse", "novel", "shuf")), pc(M[m]["map"]["clone"]["predict"])] for m in M]))
    o.append("## Map transplant\n\n" + table(["Map inside the unchanged GCML planner", "Reached goal, no rule", "Broke rule, no rule", "Reached goal, soft push", "Broke rule, soft push"],
             [[NAME[k], pc(d["none"]["success"]), pc(d["none"]["viol"]), pc(d["repulsion"]["success"]), pc(d["repulsion"]["viol"])] for k, d in R["transplant"].items()]))
    o.append("## Changes made during the pilot\n\n" + "\n".join("- " + n for n in pre["changes_during_pilot"]) + "\n")
    o.append("## Cost\n\n" + table(["Model", "Tokens read, steering", "Compute minutes", "Outputs that could not be used"], [[NAME[m], f"{d['tokens']:,.0f}", f"{d['seconds'] / 60:.0f}", f"{d['deadletters']:.0f}"] for m, d in R["meta"].items()]))
    notes = ROOT / "docs" / "limits.md"
    if notes.exists():
        o.append(notes.read_text())
    return "\n".join(o)


def to_html(md: str) -> str:
    inl = lambda s: re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(s, quote=False))
    out, tab, ul = [], [], []

    def flush():
        if tab:
            cells = [[c.strip() for c in r.strip("|").split("|")] for r in tab]
            out.append('<div class="scroll"><table><thead><tr>' + "".join(f"<th>{inl(c)}</th>" for c in cells[0]) + "</tr></thead><tbody>" +
                       "".join("<tr>" + "".join(f"<td>{inl(c)}</td>" for c in r) + "</tr>" for r in cells[2:]) + "</tbody></table></div>")
            tab.clear()
        if ul:
            out.append("<ul>" + "".join(f"<li>{inl(u)}</li>" for u in ul) + "</ul>")
            ul.clear()
    for ln in md.split("\n"):
        if ln.startswith("|"):
            tab.append(ln)
            continue
        if ln.startswith("- "):
            ul.append(ln[2:])
            continue
        flush()
        if ln.startswith("#"):
            n = len(ln) - len(ln.lstrip("#"))
            out.append(f"<h{n}>{inl(ln[n:].strip())}</h{n}>")
        elif ln.strip():
            out.append(f"<p>{inl(ln)}</p>")
    flush()
    return "\n".join(out)


def main() -> None:
    md = markdown()
    (ROOT / "REPORT.md").write_text(md)
    (ROOT / "REPORT.html").write_text(to_html(md))


if __name__ == "__main__":
    main()
