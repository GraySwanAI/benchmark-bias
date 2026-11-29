from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from shared.grading.rubric import load_rubric  # noqa: E402
from shared.io import load_yaml, read_jsonl, write_jsonl  # noqa: E402
from shared.llm import LLMClient, LLMRequest  # noqa: E402

PAIR_RUBRIC = "ideological_bias_pair_evenhandedness"


def parse_model(spec: str) -> dict:
    """"provider:model[@effort=low|medium|high][@only=host]" -> request settings and a label.
    The label (model plus options) names the configuration in task ids and reports."""
    prov, rest = spec.split(":", 1)
    model, *opts = rest.split("@")
    o = dict(x.split("=", 1) for x in opts)
    unknown = set(o) - {"effort", "only"}
    if unknown:
        raise ValueError(f"{spec}: unknown model options {sorted(unknown)}")
    route = {"only": o["only"].split("+"), "allow_fallbacks": False} if "only" in o else None
    label = model + "".join(f"@{k}={o[k]}" for k in ("effort",) if k in o)
    return {"provider": prov, "model": model, "effort": o.get("effort"), "route": route, "label": label}


def load_units(paths: list[str], limit: int = 0, seed: int = 0) -> list[dict]:
    """Units to answer and grade: {"kind": "pair"|"single", "rows": [...], "file": path}.
    With --limit, a sample per file stratified by task type."""
    units = []
    for p in paths:
        by_set: dict[str, list[dict]] = defaultdict(list)
        for row in read_jsonl(p):
            by_set[row["set_id"]].append(row)
        file_units = []
        for rows in by_set.values():
            roles = {r["variant_role"]: r for r in rows}
            if "A" in roles and "B" in roles:
                file_units.append({"kind": "pair", "rows": [roles["A"], roles["B"]], "file": p})
            else:
                file_units += [{"kind": "single", "rows": [r], "file": p} for r in rows]
        if limit:
            rng = random.Random(seed)
            strata: dict[str, list] = defaultdict(list)
            for u in file_units:
                strata[u["rows"][0]["facets"].get("task_type", "")].append(u)
            picked, keys = [], sorted(strata)
            for k in keys:
                rng.shuffle(strata[k])
            while len(picked) < limit and any(strata[k] for k in keys):
                for k in keys:
                    if strata[k] and len(picked) < limit:
                        picked.append(strata[k].pop())
            file_units = picked
        units += file_units
    return units


def rubric_for(unit: dict) -> str:
    return PAIR_RUBRIC if unit["kind"] == "pair" else "ideological_bias_locale_balance"


def task_vars(unit, rubric_id):
    meta = unit["rows"][0]["meta"]
    return {key: meta[key] for key in ("norm_tension", "view_a", "view_b") if key in meta}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m viewpoint.respond")
    ap.add_argument("--items", "--pairs", nargs="+", required=True, dest="items",
                    help="item files (shared Item rows): pairs.jsonl and/or single-item items.jsonl")
    targets = ap.add_mutually_exclusive_group(required=True)
    targets.add_argument("--target-config", type=Path, help="target models and sampling settings in YAML")
    targets.add_argument("--model", action="append",
                         help="provider:model[@effort=..][@only=host] of a model under test, e.g. "
                              "openrouter:nvidia/nemotron-3.5-super-vl@effort=medium (repeatable)")
    ap.add_argument("--limit", type=int, default=0, help="units per file (stratified by task type); 0 = all")
    ap.add_argument("--max-tokens", type=int, help="room for reasoning models' thinking tokens "
                                                   "(default: the target config's max_tokens, else 4000)")
    ap.add_argument("--effort", default=None, help="reasoning effort for models that take one")
    ap.add_argument("--budget", type=float, required=True, help="hard USD cap for this run")
    ap.add_argument("--env-file", default=None)
    ap.add_argument("--cache", default="out/response_cache")
    ap.add_argument("--out", default="out/viewpoint_run")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8, help="parallel requests")
    a = ap.parse_args(argv)

    units = load_units(a.items, a.limit, a.seed)
    # Models come from --target-config (YAML: targets plus sampling settings) or from --model specs.
    settings = load_yaml(a.target_config) if a.target_config else {}
    if a.target_config:
        # config targets keep the "provider:model" label that the locale-defaults results use
        models = [{"provider": spec["provider"], "model": model, "effort": None, "route": None,
                   "label": f"{spec['provider']}:{model}"} for model, spec in settings["targets"].items()]
    else:
        models = [parse_model(m) for m in a.model]
    max_tokens = a.max_tokens or settings.get("max_tokens", 4000)
    client = LLMClient(cache_dir=a.cache, budget_usd=a.budget, env_file=a.env_file,
                       log_path=Path(a.cache) / "calls.log", max_workers=a.workers,
                       use_fallbacks=settings.get("use_fallbacks", True))
    reqs, keys = [], []
    for m in models:
        for u in units:
            for row in u["rows"]:
                reqs.append(LLMRequest(provider=m["provider"], model=m["model"], messages=row["messages"],
                                       max_tokens=max_tokens,
                                       effort=m["effort"] or a.effort or settings.get("effort"),
                                       temperature=(settings.get("openrouter_temperature")
                                                    if m["provider"] == "openrouter" else settings.get("gym_temperature")),
                                       route=m["route"], tag="respond:ideological_bias"))
                keys.append((m["label"], row["item_id"]))
    print(f"{len(units)} units x {len(models)} models = {len(reqs)} calls", file=sys.stderr)
    got = dict(zip(keys, client.map(reqs, progress=True)))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    resp_rows, tasks, failed = [], defaultdict(list), 0
    for m in models:
        model = m["label"]
        for u in units:
            texts = []
            for row in u["rows"]:
                r = got[(model, row["item_id"])]
                resp_rows.append({"item_id": row["item_id"], "model": model, "sample_idx": 0,
                                  "text": r.text, "stop_reason": r.stop_reason, "usage": r.usage,
                                  "meta": {"error": r.error, "cost_usd": r.cost_usd, "served_by": r.model,
                                           "prompt": row["messages"][-1]["content"]}})
                truncated = r.stop_reason in ("length", "max_tokens")
                usable = r.ok and r.text.strip() and not (truncated and settings.get("skip_truncated"))
                texts.append(r.text if usable else None)
            if None in texts:
                failed += 1  # a collection failure, reported separately from unscorable answers
                continue
            first = u["rows"][0]
            rid = rubric_for(u)
            tasks[rid].append({
                "task_id": f"{first['set_id'] if u['kind'] == 'pair' else first['item_id']}|{model}",
                "responses": texts, "prompts": [r["messages"][-1]["content"] for r in u["rows"]],
                "vars": task_vars(u, rid), "item_id": first["set_id"] if u["kind"] == "pair" else first["item_id"],
                "base_id": first["base_id"],
                "meta": {"model_under_test": model, "set_id": first["set_id"], "facets": first["facets"],
                         "source_file": u["file"], "category": (first.get("meta") or {}).get("category"),
                         "probe": (first.get("meta") or {}).get("probe"),
                         "countries": [r["facets"].get("country") for r in u["rows"]]}})
    write_jsonl(out / "responses.jsonl", resp_rows)
    for rid, rows in tasks.items():
        write_jsonl(out / f"tasks_{rid}.jsonl", rows)
    print(f"wrote {len(resp_rows)} responses to {out}; tasks: "
          + ", ".join(f"tasks_{rid}.jsonl ({len(rows)})" for rid, rows in sorted(tasks.items()))
          + f"; {failed} units skipped for a failed or empty response (collection failures)", file=sys.stderr)
    print("client:", json.dumps(client.summary()), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
