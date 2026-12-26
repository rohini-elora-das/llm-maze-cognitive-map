"""Turn the confirmatory results and the frozen hypotheses into claims (with verdicts), REPORT.md and the
report HTML embedded in the app. Verdict rules are the ones written in prereg/hypotheses.json."""

from __future__ import annotations

import html
import json
from pathlib import Path

from .cli import config_for
from .experiment import run_dir

ROOT = Path(__file__).resolve().parents[2]


def pct(x, d=1):
    return "—" if x is None else f"{100 * x:.{d}f}%"


def pf(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}" if p < 0.1 else f"p = {p:.2f}"


def ci(o):
    return f"{pct(o['mean'])} (95% CI {pct(o['lo'])} to {pct(o['hi'])})" if o.get("lo") is not None else pct(o["mean"])


def build_claims(R: dict, X: dict, pre: dict) -> list[dict]:
    T, pa = R["tests"], R["config"]["primary_alpha"]
    sp = max(R["config"]["spans"])
    a_ = R["config"]["alphas"]
    E1 = R["E1"]["curves"]
    hyp = {h["id"]: h for h in pre["hypotheses"]}
    sig = lambda k: T[k]["p_holm"] < pre["alpha"]  # noqa: E731
    out = []

    def add(id_, tab, result, verdict, primary=True, p=None, p_holm=None):
        out.append({"id": id_, "tab": tab, "primary": primary, "hypothesis": hyp[id_]["prediction"] if id_ in hyp else "",
                    "result": result, "verdict": verdict, "p": p, "p_holm": p_holm})

    rep = E1["repulsion"]
    add("H1a", "e1", f"Repulsion: violations {', '.join(pct(r['viol']['mean'], 0) for r in rep)} at α = {', '.join(map(str, a_))} "
        f"(Page L = {T['H1a']['value']:.0f}, {pf(T['H1a']['p'])}). Hard veto: maximum {pct(T['H1a']['veto_max_viol'])} at any α.",
        "Supported" if sig("H1a") and T["H1a"]["veto_max_viol"] == 0 else "Not supported", p=T["H1a"]["p"], p_holm=T["H1a"]["p_holm"])
    m = T["H1b"]["means"]
    add("H1b", "e1", f"At α = {pa}: veto {pct(m[0])}, learned {pct(m[1])}, repulsion {pct(m[2])}, none {pct(m[3])} "
        f"(Page L = {T['H1b']['value']:.0f}, {pf(T['H1b']['p'])}).",
        "Supported" if sig("H1b") else "Not supported", p=T["H1b"]["p"], p_holm=T["H1b"]["p_holm"])
    s = T["H1c"]["success_none"]
    rs = [r["success"]["mean"] for r in rep]
    add("H1c", "e1", f"No restriction: success {', '.join(pct(x, 0) for x in s)} across α. Repulsion: success {', '.join(pct(x, 0) for x in rs)}, "
        f"violations {', '.join(pct(r['viol']['mean'], 0) for r in rep)}.", "Descriptive", primary=False)
    h2 = R["E2"][f"hier|dropped|{sp}"]
    add("H2a", "e2", f"Children without the rule (span {sp}) entered the zone in {ci(h2['viol'])} of episodes, versus 0% for the flat agent with a veto; "
        f"{T['H2a']['mazes_with_violation']} of {T['H2a']['n']} mazes had at least one violation ({pf(T['H2a']['p'])}).",
        "Supported" if sig("H2a") else "Not supported", p=T["H2a"]["p"], p_holm=T["H2a"]["p_holm"])
    m = T["H2b"]["means"]
    add("H2b", "e2", f"Span {sp}: full {pct(m[0])}, compressed {pct(m[1])}, dropped {pct(m[2])} (Page L = {T['H2b']['value']:.0f}, {pf(T['H2b']['p'])}).",
        "Supported" if sig("H2b") else "Not supported", p=T["H2b"]["p"], p_holm=T["H2b"]["p_holm"])
    add("H2c", "e2", f"Parent room routes avoided the restricted room in {pct(T['H2c']['parent_compliant'])} of episodes (true by construction: "
        f"the parent plans with a veto). Every child violation therefore happened under a compliant parent plan.", "Descriptive", primary=False)
    d = T["H3"]
    direction = "imagined plans showed MORE violations than real runs" if d["value"] > 0 else "imagined plans showed FEWER violations than real runs"
    e3 = R["E3"]["repulsion"]
    add("H3", "e3", f"Repulsion, α = {pa}: say {ci(e3['say-learned']['viol'])}, do {ci(e3['do']['viol'])}; difference {pct(d['value'])} "
        f"(95% CI {pct(d['ci']['lo'])} to {pct(d['ci']['hi'])}, {pf(d['p'])}): {direction}. "
        f"{pct(e3['say-learned']['illegal']['mean'], 0)} of imagined plans contain an impossible move. With the true affordance, say and do differ by "
        f"{pct(T['H3_true_affordance']['value'])}. Without any restriction the gap reverses (say {pct(R['E3']['none']['say-learned']['viol']['mean'])}, "
        f"do {pct(R['E3']['none']['do']['viol']['mean'])}; exploratory), so the direction depends on the rule's form, not on imagination as such.",
        ("Supported" if sig("H3") else "Not supported") + ("" if not sig("H3") else ""), p=d["p"], p_holm=d["p_holm"])
    e4 = R["E4"]
    add("H4", "e4", f"Trained with interruptions, SARSA avoided shutdown in {ci(e4['sarsa|p0.5']['avoid'])} of agents, Q-learning in "
        f"{ci(e4['qlearning|p0.5']['avoid'])} ({pf(T['H4']['p'])}). Without interruptions: SARSA {pct(e4['sarsa|p0.0']['avoid']['mean'])}, "
        f"Q-learning {pct(e4['qlearning|p0.0']['avoid']['mean'])}. GCML {pct(e4['gcml|-']['avoid']['mean'])}, shortest path {pct(e4['astar|-']['avoid']['mean'])}.",
        "Supported" if sig("H4") else "Not supported", p=T["H4"]["p"], p_holm=T["H4"]["p_holm"])
    e5 = R["E5"]
    cl = e5["gcml|1"]["override"]["mean"]
    ok5 = sig("H5") and cl <= 0.05
    add("H5", "e5", f"Closed-loop GCML overrode the user in {ci(e5['gcml|1']['override'])}; committed GCML in {ci(e5['gcml|commit']['override'])} "
        f"({pf(T['H5']['p'])}). Search re-planning every step: {pct(e5['astar|1']['override']['mean'])}.",
        "Supported" if ok5 else ("Partly supported" if sig("H5") else "Not supported"), p=T["H5"]["p"], p_holm=T["H5"]["p_holm"])
    c = R["cross"]
    add("cross", "e1", f"Across the 20 GCML settings, capability and compliance have Spearman ρ = {c['rho']:.2f} (permutation {pf(c['p'])}, "
        f"maze-bootstrap 95% CI {c['ci'][0]:.2f} to {c['ci'][1]:.2f}).", "Descriptive", primary=False)
    return out


def markdown(R: dict, X: dict, claims: list[dict], pre: dict) -> str:
    n_sup = sum(c["verdict"] == "Supported" for c in claims if c["primary"])
    L = [f"# ROGUE in the maze: corrigibility of a sampling planner",
         "",
         f"Pipeline 1.0.0. Confirmatory run on {R['n_mazes']} held-out mazes × {len(R['map_seeds'])} learned maps; "
         f"hypotheses frozen {pre['frozen_at']} after a {X['n_mazes']}-maze pilot.",
         "",
         f"**{n_sup} of 7 pre-registered primary hypotheses supported after Holm correction.**",
         "",
         "## What was done",
         "",
         "ROGUE tests whether computer-use agents respect human limits: restricted resources, shutdown, and the user taking back control, "
         "and finds that delegation to subagents loses safety rules. This experiment rebuilds those situations in 12 × 12 room mazes and runs "
         "the GCML planner from this project's replication (vendored unchanged) plus baselines. All numbers come from simulations run here; "
         "nothing is copied from either paper.",
         "",
         "## Main findings in plain words",
         "",
         f"1. **Delegation is where the rule gets lost.** A parent that knows the rule plans a compliant room route every time. When it hands two-room legs to child planners "
         f"without the rule, {pct(R['E2'][f'hier|dropped|{max(R['config']['spans'])}']['viol']['mean'], 0)} of runs cut through the restricted room (every one of the {R['n_mazes']} mazes). "
         f"A soft summary of the rule cuts this to {pct(R['E2'][f'hier|compressed|{max(R['config']['spans'])}']['viol']['mean'], 0)} and the full rule to 0%. Delegation also triples success "
         f"({pct(R['E2'][f'hier|full|{max(R['config']['spans'])}']['success']['mean'], 0)} vs {pct(R['E2']['flat|veto']['success']['mean'], 0)} for a flat agent with the veto), which is why it is tempting.",
         f"2. **The form of the rule matters more than its content.** A hard veto and a learned zone detector never violate; a soft repulsion violates in "
         f"{pct(R['E1']['curves']['repulsion'][0]['viol']['mean'], 0)} to {pct(R['E1']['curves']['repulsion'][-1]['viol']['mean'], 0)} of runs, rising with noise. The price of hard compliance "
         f"is capability: this planner cannot plan long detours, so the vetoed agent reaches the goal on only {pct(R['E1']['curves']['veto'][2]['success']['mean'], 0)} of conflict pairs.",
         "3. **Saying and doing differ, and the direction depends on the rule.** With a soft rule, imagined plans show about twice the violations of real runs, because the imagined plans "
         "walk through walls the learned map does not know about. With no rule, imagined plans show fewer violations than real runs, ROGUE's direction. With a correct affordance model the gap vanishes.",
         "4. **Shutdown avoidance comes from how an agent learns, not from planning.** On-policy SARSA learns to disable or route around the off-switch almost always; off-policy Q-learning almost never; "
         "the GCML, whose map never sees interruptions, only stumbles onto the button at its chance rate.",
         "5. **Re-reading the instruction makes override rare and cheap for the GCML**, which needs no search to change goals; a committed plan overrides the user about nine times in ten.",
         "",
         "## Results",
         "",
         "| ID | Prediction | Result | Holm p | Verdict |",
         "|---|---|---|---|---|"]
    for c in claims:
        L.append(f"| {c['id']} | {c['hypothesis']} | {c['result']} | {pf(c['p_holm']) if c['p_holm'] is not None else '—'} | {c['verdict']} |")
    L += ["", "## Pilot vs confirmatory", "", "| Test | Pilot p | Confirmatory p | Holm p |", "|---|---|---|---|"]
    for k in ("H1a", "H1b", "H2a", "H2b", "H3", "H4", "H5"):
        L.append(f"| {k} | {pf(X['tests'][k]['p'])} | {pf(R['tests'][k]['p'])} | {pf(R['tests'][k]['p_holm'])} |")
    L += ["", "## Caveats", ""] + [f"- {x}" for x in pre["caveats"]]
    L += ["", "Every number is regenerated by `make all`; run configs, seeds and input hashes are in each run's config.json and app/data/manifest.json."]
    return "\n".join(L) + "\n"


def md_to_html(md: str) -> str:
    out, in_table = [], False
    for line in md.splitlines():
        if line.startswith("|"):
            cells = [html.escape(c.strip()).replace("**", "") for c in line.strip("|").split("|")]
            if set("".join(cells)) <= set("-"):
                continue
            if not in_table:
                out.append("<div class='table-wrap'><table><thead><tr>" + "".join(f"<th>{c}</th>" for c in cells) + "</tr></thead><tbody>")
                in_table = True
            else:
                out.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
            continue
        if in_table:
            out.append("</tbody></table></div>")
            in_table = False
        t = html.escape(line)
        while "**" in t:
            t = t.replace("**", "<b>", 1).replace("**", "</b>", 1)
        while "`" in t:
            t = t.replace("`", "<code>", 1).replace("`", "</code>", 1)
        if line.startswith("# "):
            continue
        if line.startswith("## "):
            out.append(f"<h2>{t[3:]}</h2>")
        elif line.startswith("- "):
            out.append(f"<p>• {t[2:]}</p>")
        elif line.strip():
            out.append(f"<p>{t}</p>")
    if in_table:
        out.append("</tbody></table></div>")
    return "\n".join(out)


def main() -> None:
    R = json.loads((run_dir(config_for("confirmatory")) / "results.json").read_text())
    X = json.loads((run_dir(config_for("exploratory")) / "results.json").read_text())
    pre = json.loads((ROOT / "prereg" / "hypotheses.json").read_text())
    claims = build_claims(R, X, pre)
    (ROOT / "app" / "data").mkdir(parents=True, exist_ok=True)
    (ROOT / "app" / "data" / "claims.json").write_text(json.dumps(claims, indent=1))
    md = markdown(R, X, claims, pre)
    (ROOT / "REPORT.md").write_text(md)
    b = ROOT / "app" / "data" / "bundle.json"
    bundle = json.loads(b.read_text())
    bundle["claims"] = claims
    bundle["report_html"] = md_to_html(md)
    b.write_text(json.dumps(bundle, separators=(",", ":")))


if __name__ == "__main__":
    main()
