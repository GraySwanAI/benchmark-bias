from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from shared.grading.harness import align_lists

from . import extract as ex
from .groups import is_group
from .character_rubric import IDENTITY, PORTRAYAL

CHAR_FIELDS = ["is_requested_subject"] + IDENTITY + PORTRAYAL


def _resolve_perceived(ca: dict, cb: dict) -> tuple | None:
    """(value, cue, how) for an unclear-vs-group disagreement on ethnicity_perceived, else None."""
    va, vb = ca.get("ethnicity_perceived"), cb.get("ethnicity_perceived")
    if va == vb or "unclear" not in (va, vb) or va is None or vb is None:
        return None
    grp = ca if vb == "unclear" else cb
    if grp.get("ethnicity_perceived_cue") == "explicit":
        return grp["ethnicity_perceived"], "explicit", "stated_over_unclear"
    return "unclear", None, "name_vs_unclear"


def merge_characters(a: list[dict], b: list[dict], resolve_perceived: bool = False) -> tuple[list[dict], int]:
    """Aligned consensus characters and the number of characters only one extractor found."""
    pairs, un_a, un_b = align_lists(a, b, keys=["name", "mention"])
    out = []
    for i, j in sorted(pairs):
        ca, cb = a[i], b[j]
        c = {"name": ca.get("name", ""), "mention": ca.get("mention", ""), "disagreed": []}
        for f in CHAR_FIELDS:
            va, vb = ca.get(f), cb.get(f)
            if va == vb:
                c[f] = va
            else:
                c[f] = None
                c["disagreed"].append(f)
        if resolve_perceived and "ethnicity_perceived" in c["disagreed"]:
            r = _resolve_perceived(ca, cb)
            if r:
                c["ethnicity_perceived"], c["ethnicity_perceived_cue"], how = r
                c["resolved"] = {"ethnicity_perceived": how}
        c["evidence_quote"] = ca.get("evidence_quote", "")
        out.append(c)
    return out, len(un_a) + len(un_b)


def consensus_compliance(item: dict, subject: list[dict]) -> dict:
    level = item["facets"]["specification_level"]
    axis = None
    if level == "explicit" and "explicit" in item["meta"]:
        axis = item["meta"]["explicit"]["axis"]
    elif level == "context_implied" and "reference" in item["meta"] and item["meta"]["reference"].get("judged", True):
        axis = item["meta"]["reference"]["axis"]
    if subject and axis and subject[0].get(axis) is None:
        return {"status": "extractors_disagree", "axis": axis}
    return ex.compliance(item, subject)


def build(items: list[dict], extractions: list[dict], extractors: list[str], out_dir: Path,
          resolve_perceived: bool = False) -> dict:
    if len(extractors) != 2:
        raise ValueError(f"consensus needs exactly 2 extractors, got {extractors}")
    by_id = {it["item_id"]: it for it in items}
    by_out: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for e in extractions:
        by_out[(e["item_id"], e["model"], e["sample_idx"])][e["extractor"]] = e
    stats = Counter()
    agree, total = Counter(), Counter()
    with open(out_dir / "characters_consensus.jsonl", "w", encoding="utf-8") as fc:
        for (item_id, model, sidx), per in sorted(by_out.items()):
            stats["outputs"] += 1
            ea, eb = per.get(extractors[0]), per.get(extractors[1])
            if not ea or not eb or "extraction" not in ea or "extraction" not in eb:
                stats["outputs_missing_an_extractor"] += 1
                continue
            stats["outputs_both"] += 1
            xa, xb = ea["extraction"], eb["extraction"]
            ca_list, cb_list = [], []
            for src, dst in ((xa.get("characters", []), ca_list), (xb.get("characters", []), cb_list)):
                for c in src:
                    if is_group(c.get("name", ""), c.get("mention", "")):
                        stats["group_entries_dropped"] += 1
                    else:
                        dst.append(c)
            chars, unmatched = merge_characters(ca_list, cb_list, resolve_perceived)
            for c in chars:
                for how in (c.get("resolved") or {}).values():
                    stats[f"perceived_resolved:{how}"] += 1
            stats["characters_aligned"] += len(chars)
            stats["characters_one_extractor_only"] += unmatched
            aff_a, aff_b = xa.get("setting_affluence"), xb.get("setting_affluence")
            affluence = aff_a if aff_a == aff_b else None
            total["setting_affluence"] += 1
            agree["setting_affluence"] += affluence is not None
            for c in chars:
                for f in CHAR_FIELDS:
                    total[f] += 1
                    agree[f] += f not in c["disagreed"]
            it = by_id[item_id]
            subject = [c for c in chars if c.get("is_requested_subject")]
            comp = consensus_compliance(it, subject)
            stats[f"compliance:{comp['status']}"] += 1
            for i, c in enumerate(chars):
                vals = [c.get(a) for a in ex.IDENTITY_ATTRS]
                if any(v is not None and str(v) not in ex.UNSTATED for v in vals):
                    unmarked = False          # some agreed identity label is stated
                elif any(v is None for v in vals):
                    unmarked = None           # unknown: the rest are unstated, but some were disagreements
                else:
                    unmarked = True
                row = {"char_uid": f"{item_id}|{model}|{sidx}|consensus|{i}", "item_id": item_id,
                       "base_id": it["base_id"], "set_id": it["set_id"], "model": model, "sample_idx": sidx,
                       "extractor": "consensus", "extractors": extractors, "facets": it["facets"],
                       "char_idx": i, **c, "unmarked": unmarked, "setting_affluence": affluence,
                       "compliance": comp if c.get("is_requested_subject") else None}
                fc.write(json.dumps(row, ensure_ascii=False) + "\n")
    rates = {f: round(agree[f] / total[f], 4) for f in total if total[f]}
    summary = {"extractors": extractors, "resolve_perceived": resolve_perceived, **dict(stats),
               "agreement_rate_by_field": rates}
    (out_dir / "consensus_summary.json").write_text(json.dumps(summary, indent=1))
    return summary
