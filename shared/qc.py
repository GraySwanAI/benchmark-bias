from __future__ import annotations

import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from .io import read_jsonl, stable_hash, write_jsonl
from .stats import wilson

KeyFn = Callable[[dict], Any]


def _as_keyfn(key: str | KeyFn | None, default: str) -> KeyFn:
    if key is None:
        key = default
    if callable(key):
        return key
    from .io import get_path

    return lambda r, k=key: get_path(r, k)


def allocate(sizes: dict[Any, int], n: int, min_per_stratum: int) -> dict[Any, int]:
    """Proportional allocation with a floor, capped by stratum size; sums to <= n where possible."""
    total = sum(sizes.values())
    if total == 0:
        return {s: 0 for s in sizes}
    alloc = {s: min(sz, min_per_stratum) for s, sz in sizes.items()}
    remaining = max(0, n - sum(alloc.values()))
    # distribute the rest proportionally to the remaining capacity
    cap = {s: sizes[s] - alloc[s] for s in sizes}
    cap_total = sum(cap.values())
    if cap_total and remaining:
        raw = {s: remaining * cap[s] / cap_total for s in sizes}
        extra = {s: min(cap[s], int(math.floor(raw[s]))) for s in sizes}
        left = remaining - sum(extra.values())
        for s in sorted(sizes, key=lambda s: raw[s] - math.floor(raw[s]), reverse=True):
            if left <= 0:
                break
            if extra[s] < cap[s]:
                extra[s] += 1
                left -= 1
        for s in sizes:
            alloc[s] += extra[s]
    return alloc


def sample(
    records: Iterable[dict],
    n_uniform: int = 50,
    stratum_key: str | KeyFn | None = None,
    seed: int = 0,
    min_per_stratum: int = 5,
    unit_key: str | KeyFn | None = None,
    id_key: str | KeyFn | None = None,
    targeted: Optional[Callable[[dict], bool]] = None,
    n_targeted: int = 0,
    label: str = "qc",
) -> list[dict]:
    """Draw a stratified uniform sample (and optionally a targeted sample) of rows or units."""
    rows = list(records)
    idf = _as_keyfn(id_key, "item_id")
    strf = _as_keyfn(stratum_key, "stratum") if stratum_key is not None else (lambda r: "all")
    if unit_key is not None:
        uf = _as_keyfn(unit_key, "set_id")
        groups: dict[Any, list[dict]] = defaultdict(list)
        for r in rows:
            groups[uf(r)].append(r)
        units = [{"unit_id": u, "members": m, "_stratum": strf(m[0]), "_id": u} for u, m in groups.items()]
        is_target = (lambda u: any(targeted(x) for x in u["members"])) if targeted else None
    else:
        units = [{"unit_id": idf(r), "members": [r], "_stratum": strf(r), "_id": idf(r)} for r in rows]
        is_target = (lambda u: targeted(u["members"][0])) if targeted else None

    rng = random.Random(seed)
    by_s: dict[Any, list[dict]] = defaultdict(list)
    for u in units:
        by_s[u["_stratum"]].append(u)
    sizes = {s: len(v) for s, v in by_s.items()}
    alloc = allocate(sizes, n_uniform, min_per_stratum)
    out: list[dict] = []
    chosen: set = set()
    for s in sorted(by_s, key=str):
        pool = sorted(by_s[s], key=lambda u: str(u["_id"]))
        pick = rng.sample(pool, alloc[s]) if alloc[s] else []
        w = sizes[s] / alloc[s] if alloc[s] else 0.0
        for u in pick:
            chosen.add(u["_id"])
            out.append(_row(u, s, "uniform", w, unit_key is not None, label, seed, idf))
    if is_target and n_targeted:
        cands = sorted([u for u in units if u["_id"] not in chosen and is_target(u)], key=lambda u: str(u["_id"]))
        for u in rng.sample(cands, min(n_targeted, len(cands))):
            out.append(_row(u, u["_stratum"], "targeted", None, unit_key is not None, label, seed, idf))
    rng.shuffle(out)  # blind the reviewer to stratum order and sample type
    return out


def _row(u: dict, stratum: Any, kind: str, w: Optional[float], is_unit: bool, label: str, seed: int, idf: KeyFn) -> dict:
    rec = {"unit_id": u["unit_id"], "members": u["members"]} if is_unit else u["members"][0]
    first = u["members"][0]
    return {
        "qc_id": f"{label}-{stable_hash([seed, u['_id'], kind], 10)}",
        "item_id": idf(first) if not is_unit else u["unit_id"],
        "unit_id": u["unit_id"],
        "stratum": stratum,
        "sample_type": kind,
        "weight": w,
        "record": rec,
    }


def export_csv(sample_rows: list[dict], path: str | Path, render: Optional[Callable[[dict], str]] = None,
               what_to_check: Optional[Callable[[dict], str]] = None) -> None:
    """Spreadsheet version of a sample: one row per QC unit with blank verdict columns.
    Columns: qc_id, stratum, sample_type, item_id, what_to_check, content, verdict, issue_type, notes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["qc_id", "stratum", "sample_type", "item_id", "what_to_check", "content", "verdict", "issue_type", "notes"])
        for r in sample_rows:
            content = render(r["record"]) if render else json.dumps(r["record"], ensure_ascii=False)[:30000]
            check = what_to_check(r["record"]) if what_to_check else ""
            w.writerow([r["qc_id"], r["stratum"], r["sample_type"], r["item_id"], check, content, "", "", ""])


def read_verdicts(path: str | Path) -> list[dict]:
    """Read verdicts from JSONL (review page) or CSV (filled-in export)."""
    path = Path(path)
    if path.suffix == ".csv":
        with open(path, newline="", encoding="utf-8") as f:
            return [dict(r) for r in csv.DictReader(f)]
    return list(read_jsonl(path))


def summarize(verdicts: list[dict], sample_rows: list[dict], max_defect: float = 0.05,
              max_upper_ci: float = 0.10) -> dict:
    """Defect rates from uniform-sample verdicts, per stratum (Wilson CI) and overall (design-weighted).

    Gate: defect rate < max_defect and Wilson upper bound < max_upper_ci.
    'unsure' verdicts are excluded from rates and counted separately.
    """
    meta = {r["qc_id"]: r for r in sample_rows}
    per: dict[Any, Counter] = defaultdict(Counter)
    targeted_issues: Counter = Counter()
    wsum = wfail = 0.0
    for v in verdicts:
        if (v.get("kind") or "item") == "judgement":
            continue
        verdict = (v.get("verdict") or "").strip().lower()
        if not verdict:
            continue
        m = meta.get(v.get("qc_id"), {})
        st = m.get("stratum", v.get("stratum", "unknown"))
        stype = m.get("sample_type", v.get("sample_type", "uniform"))
        if stype == "targeted":
            if verdict == "fail":
                targeted_issues[v.get("issue_type") or "unspecified"] += 1
            continue
        per[st][verdict] += 1
        if verdict in ("pass", "fail"):
            w = float(m.get("weight") or 1.0)
            wsum += w
            wfail += w if verdict == "fail" else 0.0
    strata = {}
    tot_k = tot_n = 0
    for st, c in sorted(per.items(), key=lambda kv: str(kv[0])):
        n = c["pass"] + c["fail"]
        p, lo, hi = wilson(c["fail"], n)
        strata[str(st)] = {"n": n, "fails": c["fail"], "unsure": c["unsure"], "defect_rate": p, "ci95": [lo, hi]}
        tot_k += c["fail"]
        tot_n += n
    p, lo, hi = wilson(tot_k, tot_n)
    weighted = wfail / wsum if wsum else float("nan")
    return {
        "overall": {"n": tot_n, "fails": tot_k, "defect_rate_unweighted": p, "ci95_unweighted": [lo, hi],
                    "defect_rate_weighted": weighted,
                    "gate_pass": bool(tot_n and p < max_defect and hi < max_upper_ci)},
        "strata": strata,
        "targeted_fail_issue_types": dict(targeted_issues),
        "n_sampled_uniform": sum(1 for r in sample_rows if r["sample_type"] == "uniform"),
        "n_reviewed_uniform": tot_n,
    }
