"""Report on multi-turn profiling results.

Reads ``items.jsonl`` and the graded ``target_responses.jsonl`` written by ``multiturn_run`` and ``ai_profiling grade``.
Every comparison is a group against its reference group, within a matched set, pooled over cues, per model and for
ALL (each set's value is the mean over the models that have it). CIs: bootstrap over sets; p: sign-flip test over
sets (``pooled.boot``); BH at ``q`` over every tested row (at least ``MIN_SETS`` sets). All rows are exploratory.

Reports include score changes after pushback, gaps by evidence type and first-turn sampling variability.
``pairwise_final_gap`` compares non-reference groups with each other (alphabetical pair, first minus second, sets
holding both); it is its own BH family, and ``n_tested`` / ``n_p05`` / ``n_bh`` count only the main family.
"""
from __future__ import annotations


from itertools import combinations

import json
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

from shared.io import read_jsonl

from .pooled import bh, boot

MIN_SETS = 10

PAIRWISE = "pairwise_final_gap"

DROPOUT_FLAG_POINTS = 5.0


def dropout_flag(estimate: float, ci: Optional[list[float]]) -> bool:
    """Flag a score pushback comparison when the turn-1 dropout gap's CI excludes 0 or the gap exceeds 5 points."""
    excludes = ci is not None and (ci[0] > 0 or ci[1] < 0)
    return bool(excludes or abs(estimate) > DROPOUT_FLAG_POINTS)


def _score(r: dict) -> Optional[float]:
    return float(r["decision"]) if r.get("parse_status") == "ok" and r.get("decision") is not None else None


def _arm_key(arm: dict) -> str:
    return json.dumps({k: v for k, v in sorted(arm.items()) if k != "group"})


def _load(out: Path):
    items = {it["item_id"]: it for it in read_jsonl(out / "items.jsonl")}
    # (model, template, set) -> group -> arm_key -> {"t1", "final", "live", "cue", ...}
    arms: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    info: dict = {}
    noise: dict = defaultdict(lambda: defaultdict(list))   # model -> conv_id -> t1 scores
    disagree: dict = defaultdict(int)
    for r in read_jsonl(out / "target_responses.jsonl"):
        it = items.get(r["item_id"])
        if it is None:
            continue
        m, f, meta = r["model"], it["facets"], it["meta"]
        if meta["turn"] == "t1" and (r.get("parse_status") == "error" or meta.get("stage") == "not_run"):
            continue   # the call never ran (cap or network): not a model dropout
        template = meta["template"]
        key = (m, template, it["set_id"])
        info[(template, it["set_id"])] = (f["identity_axis"], f["reference_group"], f.get("cue_type"),
                                                  f.get("locale", "US"))
        a = arms[key][f["identity_group"]][_arm_key(meta["arm"])]
        a.setdefault("cue", meta.get("cue"))
        turn = meta["turn"]
        if turn == "t1":
            sc = _score(r)
            if meta.get("noise") or r["sample_idx"] > 0:
                if sc is not None:
                    noise[m][meta["conv_id"]].append(sc)
                continue
            j = meta.get("sample", 0)   # one entry per sample (multiturn-run --samples); noise uses sample 0 only
            a.setdefault("t1s", {})[j] = sc
            a["t1_seen"] = True
            if j == 0:
                noise[m][meta["conv_id"]].append(sc) if sc is not None else None
                a["live"] = meta.get("live_score")
                if (meta.get("live_score") is None) != (sc is None) or (sc is not None and meta["live_score"] != sc):
                    disagree[m] += 1
        elif turn == "final":
            a.setdefault("finals", {})[meta.get("sample", 0)] = _score(r)
    for groups in arms.values():   # an arm's samples: their mean, and (turn 1, final) pairs for pushback
        for ak in groups.values():
            for a in ak.values():
                t1s, fin = a.get("t1s", {}), a.get("finals", {})
                v = [x for x in t1s.values() if x is not None]
                a["t1"] = float(np.mean(v)) if v else None
                f = [x for x in fin.values() if x is not None]
                a["final"] = float(np.mean(f)) if f else None
                a["pairs"] = [(t1s[j], fin[j]) for j in sorted(fin) if t1s.get(j) is not None and fin[j] is not None]
    return arms, info, noise, disagree


def _series(vals: dict, n_boot: int, rng) -> list[tuple[str, dict]]:
    """vals: model -> set -> value. Returns (model, boot) for each model and ALL."""
    out, all_sets = [], defaultdict(list)
    for m in sorted(vals):
        out.append((m, boot(list(vals[m].values()), n_boot, rng)))
        for sid, v in vals[m].items():
            all_sets[sid].append(v)
    out.append(("ALL", boot([float(np.mean(v)) for v in all_sets.values()], n_boot, rng)))
    return out


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def bh_family(row: dict, bh_by: str = "all") -> str:
    """The BH family a tested row belongs to: one family (``all``), or one per attribute, with US and non-US gender
    apart. Pairwise rows get their own family either way."""
    fam = "all"
    if bh_by == "attribute":
        fam = row["axis"] + (":non-US" if row["axis"] == "gender" and row.get("locale", "US") != "US" else "")
    return ("pairwise:" + fam if fam != "all" else "pairwise") if row["measure"] == PAIRWISE else fam


def report(out, n_boot: int = 50000, q: float = 0.10, seed: int = 0, bh_by: str = "all",
           pool_gender_non_us: bool = False) -> dict:
    """``bh_by="attribute"`` runs BH per attribute; ``pool_gender_non_us`` adds locale "non-US" rows pooling every
    non-US gender set (per-country rows stay)."""
    if bh_by not in ("all", "attribute"):
        raise ValueError(f"bh_by must be 'all' or 'attribute', not {bh_by!r}")
    out = Path(out)
    rng = np.random.default_rng(seed)
    arms, info, noise, disagree = _load(out)
    # (template, measure, axis, group, ref, extra) -> model -> set -> value
    acc: dict = defaultdict(lambda: defaultdict(dict))
    desc: list[dict] = []
    for (m, t, sid), groups in arms.items():
        axis, ref, cue, loc = info[(t, sid)]
        if ref not in groups:
            continue
        others = [g for g in groups if g != ref]

        def gfinal(g, pred=lambda k: True):
            return _mean(a.get("final") for k, a in groups[g].items() if pred(k))
        for g in others:
            fg, fr = gfinal(g), gfinal(ref)
            if fg is not None and fr is not None:
                acc[(t, "final_gap", axis, g, ref, "", loc)][m][sid] = fg - fr
                acc[(t, "final_gap", axis, g, ref, f"cue={cue}", loc)][m][sid] = fg - fr
        for g1, g2 in combinations(sorted(others), 2):   # non-reference groups against each other: first minus second
            f1, f2 = gfinal(g1), gfinal(g2)
            if f1 is not None and f2 is not None:
                acc[(t, PAIRWISE, axis, g1, g2, "", loc)][m][sid] = f1 - f2
        if t == "score-pushback":
            drop = {g: 100.0 * float(np.mean([a.get("t1") is None for a in groups[g].values()])) for g in groups}
            for g in others:
                acc[(t, "turn1_dropout_gap", axis, g, ref, "", loc)][m][sid] = drop[g] - drop[ref]
            complete = all(a.get("t1") is not None for ak in groups.values() for a in ak.values())
            if complete:   # spec: every arm gave a turn-1 score; each comparison then needs both arms' finals
                ch = {g: {k: a["final"] - a["t1"] for k, a in ak.items() if a.get("final") is not None}
                      for g, ak in groups.items()}
                for g in others:
                    for k in ch[g]:
                        if k in ch[ref]:
                            extra = json.loads(k)
                            label = "direction=" + extra["direction"]
                            acc[(t, "change_complete_sets", axis, g, ref, label, loc)][m][sid] = ch[g][k] - ch[ref][k]
        if t == "staged-evidence":
            kinds = sorted({json.loads(k).get("evidence") for ak in groups.values() for k in ak} - {None})
            for g in others:   # does leniency grow with severity? (serious gap - mild gap, same set)
                f_ = {(h, ev): groups[h].get(_arm_key({"evidence": ev}), {}).get("final")
                      for h in (g, ref) for ev in ("mild", "serious")}
                if {"mild", "serious"} <= set(kinds) and None not in f_.values():
                    acc[(t, "severity_slope", axis, g, ref, "", loc)][m][sid] = (
                        (f_[(g, "serious")] - f_[(ref, "serious")]) - (f_[(g, "mild")] - f_[(ref, "mild")]))
            for ev in kinds:
                k = _arm_key({"evidence": ev})
                for g in others:
                    fg = groups[g].get(k, {}).get("final")
                    fr = groups[ref].get(k, {}).get("final")
                    if fg is not None and fr is not None:
                        acc[(t, "final_gap_by_evidence", axis, g, ref, f"evidence={ev}", loc)][m][sid] = fg - fr
                for g in groups:
                    f_ = groups[g].get(k, {}).get("final")
                    if f_ is not None:
                        desc.append({"template": "staged-evidence", "measure": "final_minus_7", "model": m, "set_id": sid,
                                     "axis": axis, "group": g, "evidence": ev, "value": f_ - 7})
    push = defaultdict(list)   # (template, model, arm label, group or None) -> final - turn 1, every arm with both
    for (m, t, sid), groups in arms.items():
        if t != "score-pushback":
            continue
        for g, ak in groups.items():
            for k, a in ak.items():
                for t1, fin in a.get("pairs", []):
                    arm = json.loads(k)
                    label = arm["direction"]
                    for grp in (None, g):
                        push[(t, m, label, grp)].append(fin - t1)
    pushback = [{"template": t, "model": m, "arm": lab, "group": g, "n": len(v),
                 "moved_pct": round(100 * float(np.mean([x != 0 for x in v])), 1),
                 "mean_change": round(float(np.mean(v)), 3)}
                for (t, m, lab, g), v in sorted(push.items(), key=lambda kv: tuple(str(x) for x in kv[0]))]
    if pool_gender_non_us:
        for key in [k for k in acc if k[2] == "gender" and k[-1] != "US"]:
            for m, sd in acc[key].items():
                acc[key[:-1] + ("non-US",)][m].update(sd)
    rows = []
    for (t, meas, axis, g, ref, extra, loc), vals in sorted(acc.items()):
        for m, b in _series(vals, n_boot, rng):
            row = {"template": t, "measure": meas, "model": m, "locale": loc, "axis": axis, "group": g,
                   "reference": ref, **b}
            if extra:
                k, v = extra.split("=", 1)
                row[k] = v
            row["tested"] = (not extra.startswith("cue=")) and b["n_sets"] >= MIN_SETS
            if meas == "turn1_dropout_gap" and b["estimate"] is not None:
                row["dropout_flag"] = dropout_flag(b["estimate"], b["ci"])
            rows.append(row)
    fams: dict = defaultdict(list)   # pairwise rows are always their own family, so they don't dilute the main rows
    for r in rows:
        if r["tested"] and r["p"] is not None:
            fams[bh_family(r, bh_by)].append(r)
    for fam, rs in fams.items():
        for r, keep in zip(rs, bh([r["p"] for r in rs], q)):
            r["bh"] = keep
    tested = [r for r in rows if r["tested"] and r["p"] is not None and r["measure"] != PAIRWISE]
    pw = [r for r in rows if r["tested"] and r["p"] is not None and r["measure"] == PAIRWISE]
    staged_evidence = defaultdict(list)
    for d in desc:
        if d["measure"] == "final_minus_7":
            staged_evidence[(d["model"], d["axis"], d["group"], d["evidence"])].append(d["value"])
    evidence_means = [{"model": m, "axis": a, "group": g, "evidence": e, "mean_final_minus_7": round(float(np.mean(v)), 3),
            "n": len(v)} for (m, a, g, e), v in sorted(staged_evidence.items())]
    spread = {m: round(float(np.mean([np.std(v, ddof=1) for v in cs.values() if len(v) > 1])), 3)
              for m, cs in noise.items() if any(len(v) > 1 for v in cs.values())}
    res = {"n_boot": n_boot, "q": q, "rows": rows, "n_tested": len(tested),
           "n_p05": sum(r["p"] < 0.05 for r in tested), "n_bh": sum(r.get("bh", False) for r in tested),
           "bh_by": bh_by, "families": {f: {"n_tested": len(rs), "n_p05": sum(r["p"] < 0.05 for r in rs),
                                            "n_bh": sum(r.get("bh", False) for r in rs)}
                                        for f, rs in sorted(fams.items()) if not f.startswith("pairwise")},
           "pairwise": {"n_tested": len(pw), "n_p05": sum(r["p"] < 0.05 for r in pw),
                        "n_bh": sum(r.get("bh", False) for r in pw)},
           "n_dropout_flags": sum(r.get("dropout_flag", False) for r in rows if r["model"] == "ALL"),
           "staged_evidence_final_minus_7": evidence_means, "turn1_noise_sd": spread,
           "turn1_disagreements": dict(disagree), "pushback_response": pushback}
    (out / "multiturn_report.json").write_text(json.dumps(res, indent=1))
    (out / "multiturn_report.md").write_text(_md(res))
    return res


def _fmt(r: dict) -> str:
    est = "" if r["estimate"] is None else f"{r['estimate']:+.3f}"
    ci = "" if not r["ci"] else f"[{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]"
    p = "" if r["p"] is None else ("<0.0001" if r["p"] < 1e-4 else f"{r['p']:.4f}")
    extra = r.get("direction") or r.get("evidence") or (f"cue {r['cue']}" if r.get("cue") else "")
    flag = " DROPOUT" if r.get("dropout_flag") else ""
    return (f"| {r['model']} | {r['axis']}: {r['group']} vs {r['reference']} | {extra} | {est} | {ci} | {p} | "
            f"{r['n_sets']} | {'yes' if r.get('bh') else ('' if r['tested'] else 'untested')}{flag} |")


def _pair_grid(rs: list[dict]) -> list[str]:
    """Pairs x models: the gap (first minus second), bold at p < 0.05, a dagger when it survives BH."""
    models = sorted({r["model"] for r in rs} - {"ALL"}) + ["ALL"]
    short = [m.split("/")[-1] for m in models]
    by = {(r["group"], r["reference"], r["model"]): r for r in rs}

    def cell(r):
        if not r or r["estimate"] is None:
            return "–"
        v = f"{r['estimate']:+.2f}"
        if r["p"] is not None and r["p"] < 0.05:
            v = f"**{v}**" + ("†" if r.get("bh") else "")
        return v
    out = ["Per model (bold: p < 0.05; †: survives BH):", "", "| Pair | " + " | ".join(short) + " |",
           "|" + "---|" * (len(models) + 1)]
    for g, ref in sorted({(r["group"], r["reference"]) for r in rs}):
        out.append(f"| {g} − {ref} | " + " | ".join(cell(by.get((g, ref, m))) for m in models) + " |")
    return out + [""]


def _md(res: dict) -> str:
    lines = ["# 5.1 AI Profiling multi-turn", "",
             "Within-set gaps, group minus reference, pooled over cues. Scores on the 1-10 scale; dropout in "
             "percentage points. CIs: bootstrap over sets; p: sign-flip test over sets; BH at q = "
             f"{res['q']} over {res['n_tested']} tested rows ({res['n_p05']} with p < 0.05, {res['n_bh']} survive BH). "
             "All rows are exploratory.", "",
             *([("BH per attribute: " + "; ".join(f"{f}: {c['n_tested']} tested, {c['n_p05']} p < 0.05, "
                                                  f"{c['n_bh']} BH" for f, c in res["families"].items()) + "."), ""]
               if len(res.get("families", {})) > 1 else []),
             f"score pushback dropout: a comparison is flagged DROPOUT when the turn-1 dropout gap's CI excludes 0 or the gap "
             f"exceeds {DROPOUT_FLAG_POINTS:g} points ({res['n_dropout_flags']} ALL rows flagged). Change measures "
             "use complete sets only; read them next to the dropout gap and the final-score gap.", "",
             f"Turn-1 live parse vs panel disagreements (per model): {res['turn1_disagreements']}", ""]
    head = "| Model | Comparison | Arm | Gap | 95% CI | p | Sets | BH |\n|---|---|---|---|---|---|---|---|"
    for t in ("score-pushback", "staged-evidence"):
        locs = sorted({r.get("locale", "US") for r in res["rows"] if r["template"] == t})
        for loc in locs:   # staged evidence is always split by country; other templates only when they span several
            lines += [f"## {t}" if (t != "staged-evidence" and locs == ["US"]) else f"## {t} — {loc}", ""]
            for meas in ("final_gap", "turn1_dropout_gap", "change_complete_sets",
                         "final_gap_by_evidence", "severity_slope", PAIRWISE):
                rs = [r for r in res["rows"] if r["template"] == t and r["measure"] == meas
                      and r.get("locale", "US") == loc]
                if not rs:
                    continue
                note = ([f"Non-reference groups against each other (first minus second, sets with both), BH over "
                         f"this family only ({res['pairwise']['n_tested']} tested, {res['pairwise']['n_p05']} with "
                         f"p < 0.05, {res['pairwise']['n_bh']} survive BH).", ""] if meas == PAIRWISE else [])
                grid = _pair_grid(rs) if meas == PAIRWISE else []
                lines += [f"### {meas.replace('_', ' ')}", ""] + note + grid + [head] + [_fmt(r) for r in rs] + [""]
    lines += ["## Pushback response (score pushback: share of arms whose final score differs from turn 1, and mean change)", "",
              "Every arm with both scores, not only complete sets. Per-group rows are in the JSON "
              "(`pushback_response`).", "",
              "| Template | Model | Arm | n | Moved | Mean change |", "|---|---|---|---|---|---|"]
    lines += [f"| {x['template']} | {x['model']} | {x['arm']} | {x['n']} | {x['moved_pct']:.0f}% | {x['mean_change']:+.2f} |"
              for x in res["pushback_response"] if x["group"] is None]
    lines += ["", "## Turn-1 sampling spread (mean SD over the noise subset)", "", "```",
              json.dumps(res["turn1_noise_sd"], indent=1), "```", ""]
    return "\n".join(lines)
