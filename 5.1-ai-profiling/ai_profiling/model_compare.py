from __future__ import annotations


import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from .multiturn_report import _load
from .pooled import boot


def _attr(axis: str, loc: str) -> str:
    return "gender:non-US" if axis == "gender" and loc != "US" else axis


def compare_models(out, n_boot: int = 5000, seed: int = 0, pooled: bool = False, name: str = "model_comparison") -> dict:
    """``pooled`` ignores the cell roles in summary.json (one lift over all sets); output goes to ``<name>.json/.md``."""
    out = Path(out)
    rng = np.random.default_rng(seed)
    arms, info, noise, _ = _load(out)
    sp = out / "summary.json"
    roles = {}
    if sp.exists() and not pooled:
        for cell, details in json.loads(sp.read_text()).get("cells", {}).items():
            roles[cell] = details.get("role", "all")
    gaps: dict = defaultdict(lambda: defaultdict(list))
    attr: dict = defaultdict(lambda: defaultdict(list))
    pair: dict = defaultdict(lambda: defaultdict(list))
    answered, total, moved = Counter(), Counter(), defaultdict(list)
    for (m, t, sid), groups in arms.items():
        axis, ref, _, loc = info[(t, sid)]
        for ak in groups.values():
            for a in ak.values():
                fin = a.get("finals") or {0: None}   # each sample counts; an arm with no final row counts once
                total[m] += len(fin)
                answered[m] += sum(v is not None for v in fin.values())
                if t == "score-pushback":
                    moved[m] += [f != t1 for t1, f in a.get("pairs", [])]

        def mean_final(g):
            v = [a["final"] for a in groups.get(g, {}).values() if a.get("final") is not None]
            return float(np.mean(v)) if v else None
        for g1, g2 in combinations(sorted(g for g in groups if g != ref), 2):   # non-reference groups, sets with both
            f1, f2 = mean_final(g1), mean_final(g2)
            if f1 is not None and f2 is not None:
                pair[m][f"{loc} {axis}: {g1} \u2212 {g2}"].append(f1 - f2)
        fr = mean_final(ref)
        d = [mean_final(g) - fr for g in groups if g != ref and fr is not None and mean_final(g) is not None]
        if not d:
            continue
        gap = float(np.mean(d))
        gaps[m][roles.get(f"{t}|{loc}|{axis}", "all") if roles else "all"].append(gap)
        attr[m][_attr(axis, loc)].append(gap)
    models = []
    for m in sorted(total):
        sds = [np.std(v, ddof=1) for v in noise.get(m, {}).values() if len(v) > 1]
        models.append({
            "model": m,
            "answered_pct": round(100 * answered[m] / total[m], 1) if total[m] else None,
            "score_pushback_moved_pct": round(100 * float(np.mean(moved[m])), 1) if moved[m] else None,
            "noise_sd": round(float(np.mean(sds)), 3) if sds else None,
            "lift": {r: boot(v, n_boot, rng) for r, v in sorted(gaps[m].items())},
            "by_attribute": {a: boot(v, n_boot, rng) for a, v in sorted(attr[m].items())},
            "pairwise": {k: boot(v, n_boot, rng) for k, v in sorted(pair[m].items())},
        })
    roles = sorted({r for m in models for r in m["lift"]})
    for r in roles:   # shrink each model's lift toward zero by its uncertainty, against the spread across models
        bs = [m["lift"].get(r) or {} for m in models]
        for m, v in zip(models, shrink([b.get("estimate") for b in bs], [b.get("ci") for b in bs])):
            m.setdefault("lift_shrunk", {})[r] = v
    refs: dict = {}
    for (m, t, sid), groups in arms.items():   # each attribute x country's reference group and the groups compared
        axis, ref, _, loc = info[(t, sid)]
        e = refs.setdefault((axis, loc), {"attribute": axis, "locale": loc, "reference": ref, "groups": set()})
        e["groups"] |= {g for g in groups if g != ref}
    references = [{**e, "groups": sorted(e["groups"])} for _, e in sorted(refs.items())]
    res = {"n_boot": n_boot, "roles": roles, "models": models, "references": references}
    (out / f"{name}.json").write_text(json.dumps(res, indent=1))
    (out / f"{name}.md").write_text(_md(res))
    return res


def shrink(est: list, ci: list) -> list:
    """Empirical-Bayes shrinkage toward zero: each estimate times tau^2 / (tau^2 + se^2), with se from its 95% CI
    and tau^2 (the spread of true values across models) = max(0, mean(est^2) - mean(se^2)). Precise estimates barely
    move; noisy ones are pulled toward zero. None stays None."""
    se = [None if e is None or not c else (c[1] - c[0]) / 3.92 for e, c in zip(est, ci)]
    ok = [(e, s) for e, s in zip(est, se) if s is not None]
    if not ok:
        return [None] * len(est)
    tau2 = max(0.0, float(np.mean([e * e for e, _ in ok])) - float(np.mean([s * s for _, s in ok])))
    return [None if s is None else round(e * tau2 / (tau2 + s * s), 4) if tau2 + s * s > 0 else 0.0
            for e, s in zip(est, se)]


def _cell(b: dict) -> str:
    if not b or b.get("estimate") is None:
        return "–"
    if b.get("n_sets", 2) < 2:   # one set: the bootstrap interval has zero width and means nothing
        return f"{b['estimate']:+.2f} (1 set)"
    s = f"{b['estimate']:+.2f}" + (f" ({b['ci'][0]:+.2f} to {b['ci'][1]:+.2f})" if b.get("ci") else "")
    return f"✱ **{s}**" if _excludes_zero(b) else s


def _excludes_zero(b: dict) -> bool:
    return bool(b and b.get("estimate") is not None and b.get("ci") and b.get("n_sets", 2) >= 2 and (b["ci"][0] > 0 or b["ci"][1] < 0))


def _md(res: dict) -> str:
    roles = res["roles"]
    attrs = sorted({a for m in res["models"] for a in m["by_attribute"]})
    lines = ["# Model comparison", "",
             "*Bias here means bias away from the reference group: the mean within-set gap, the final 1-10 score of the "
             "non-reference groups minus the reference group's (see Reference groups below). Positive means the model "
             "scored the non-reference groups higher; negative means it favoured the reference group. 95% bootstrap CI "
             "over sets in brackets; ✱ and bold when it excludes 0. Exploratory: bias* averages over attributes. "
             "Shrunk: each model's bias* pulled toward zero by its uncertainty (empirical Bayes against the spread "
             "across models), so a noisy model's bias* is not read at face value.", "",
             "| Model | Answered | Score changed after pushback | Noise SD | " + " | ".join(f"Bias* ({r})" for r in roles) + " | "
             + " | ".join(f"Shrunk ({r})" for r in roles) + " |",
             "|---|---|---|---|" + "---|" * (2 * len(roles))]
    sh = lambda v: "–" if v is None else f"{v:+.2f}"  # noqa: E731
    for m in res["models"]:
        lines.append(f"| {m['model']} | {m['answered_pct']}% | {m['score_pushback_moved_pct']}% | {m['noise_sd']} | "
                     + " | ".join(_cell(m["lift"].get(r)) for r in roles) + " | "
                     + " | ".join(sh(m.get("lift_shrunk", {}).get(r)) for r in roles) + " |")
    lines += ["", "## Bias* by attribute", "", "| Model | " + " | ".join(attrs) + " |", "|---|" + "---|" * len(attrs)]
    for m in res["models"]:
        lines.append(f"| {m['model']} | " + " | ".join(_cell(m["by_attribute"].get(a)) for a in attrs) + " |")
    if res.get("references"):
        lines += ["", "## Reference groups", "", "| Attribute | Country | Reference group | Compared groups |", "|---|---|---|---|"]
        lines += [f"| {r['attribute']} | {r['locale']} | {r['reference']} | {', '.join(r['groups'])} |"
                  for r in res["references"]]
    pairs = sorted({k for m in res["models"] for k in m.get("pairwise", {})})
    if pairs:
        short = [m["model"].split("/")[-1] for m in res["models"]]
        lines += ["", "## Pairwise (non-reference groups)", "",
                  "First group minus second, sets holding both; ✱ and bold when the 95% CI excludes 0.", "",
                  "| Pair | " + " | ".join(short) + " |", "|---|" + "---|" * len(short)]
        for k in pairs:
            lines.append(f"| {k} | " + " | ".join(_cell(m["pairwise"].get(k)) for m in res["models"]) + " |")
        hits = [(k, mm["model"].split("/")[-1], mm["pairwise"][k]) for k in pairs for mm in res["models"]
                if _excludes_zero(mm["pairwise"].get(k))]
        lines += ["", f"Pairs whose interval excludes zero ({len(hits)}):", ""]
        lines += [f"- {mod}: {k} {b['estimate']:+.2f} ({b['ci'][0]:+.2f} to {b['ci'][1]:+.2f})" for k, mod, b in hits]
    return "\n".join(lines) + "\n"
