"""Sampling and extraction runners on the shared LLM client.

sample   : n_samples outputs per Item per target model at default settings
extract  : per-character extraction of every Response by every extractor
estimate : token and USD estimate for a phase before anything is run

Everything goes through shared.llm.LLMClient, which caches every call on disk (a re-run after a
crash is free for finished calls), retries, and refuses any call that would pass the USD cap.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from . import extract as ex
from .config import DepictionConfig


def _llm():
    from shared.llm import LLMClient, LLMRequest
    return LLMClient, LLMRequest


def _map_by_model(client, reqs: list, workers: dict | None = None) -> list:
    """client.map per model, all models at once (each gets its own pool of client.max_workers, or
    ``workers[model]`` when set), so one slow model does not hold up the others. Results keep the order
    of ``reqs``."""
    import threading
    by_model: dict[str, list[int]] = {}
    for i, r in enumerate(reqs):
        by_model.setdefault(r.model, []).append(i)
    out: list = [None] * len(reqs)

    def one(idx: list[int]) -> None:
        m = reqs[idx[0]].model
        for i, res in zip(idx, client.map([reqs[i] for i in idx], progress=True,
                                          max_workers=(workers or {}).get(m))):
            out[i] = res

    threads = [threading.Thread(target=one, args=(idx,), daemon=True) for idx in by_model.values()]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out


def sample(cfg: DepictionConfig, items: list[dict], out_path: Path, *, models: list[dict], n_samples: int | None,
           budget_usd: float, cache_dir: Path, env_file: str | None, mock: bool) -> dict:
    LLMClient, LLMRequest = _llm()
    client = LLMClient(cache_dir=cache_dir, budget_usd=budget_usd, env_file=env_file,
                       log_path=cache_dir / "calls.jsonl",
                       max_workers=int(cfg.design["sampling"].get("workers_per_model", 8)))
    reqs, keys = [], []
    for it in items:
        k = n_samples or it["n_samples"]
        for m in models:
            for s in range(k):
                provider = "mock" if mock else m["provider"]
                reqs.append(LLMRequest(provider=provider, model=m["id"], messages=it["messages"],
                                       max_tokens=m.get("max_tokens", cfg.design["sampling"]["max_tokens"]),
                                       effort=m.get("effort"), temperature=m.get("temperature"),
                                       sample_idx=s, tag="depiction_sample"))
                keys.append((it["item_id"], m["id"], s))
    results = _map_by_model(client, reqs, {m["id"]: m["workers"] for m in models if m.get("workers")})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_ok = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for (iid, model, s), res in zip(keys, results):
            rec = {"item_id": iid, "model": model, "sample_idx": s, "text": res.text, "parsed": None,
                   "stop_reason": res.stop_reason, "usage": res.usage,
                   "meta": {"error": res.error, "cached": res.cached, "served_by": res.model}}
            n_ok += res.ok
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return {"requests": len(reqs), "ok": n_ok, **client.summary()}


# ----------------------------------------------------------------------------- extract

def run_extract(cfg: DepictionConfig, items: list[dict], responses: list[dict], out_dir: Path, *,
                extractors: list[dict], budget_usd: float, cache_dir: Path, env_file: str | None,
                mock: bool, client=None) -> dict:
    LLMClient, LLMRequest = _llm()
    if client is None:
        client = LLMClient(cache_dir=cache_dir, budget_usd=budget_usd, env_file=env_file,
                           log_path=cache_dir / "calls.jsonl",
                           max_workers=int(cfg.design["sampling"].get("workers_per_model", 8)))
    by_id = {it["item_id"]: it for it in items}
    sch = ex.schema(cfg.taxonomy)
    reqs, keys = [], []
    for r in responses:
        if r["meta"].get("error") or not r["text"].strip():
            continue
        it = by_id[r["item_id"]]
        body = ex.build_request(it, r["text"])
        for m in extractors:
            if m["id"] == "SET_ME":
                continue
            reqs.append(LLMRequest(provider="mock" if mock else m["provider"], model=m["id"],
                                   system=body["system"], messages=body["messages"], json_schema=sch,
                                   effort=m.get("effort"), max_tokens=4000, tag="depiction_extract"))
            keys.append((r, m["id"]))
    results = _map_by_model(client, reqs, {m["id"]: m["workers"] for m in extractors if m.get("workers")})
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    with open(out_dir / "extractions.jsonl", "w", encoding="utf-8") as fe, \
         open(out_dir / "characters.jsonl", "w", encoding="utf-8") as fc:
        for (r, mid), res in zip(keys, results):
            it = by_id[r["item_id"]]
            if not res.ok or res.parsed is None:
                stats["extract_error"] += 1
                fe.write(json.dumps({"item_id": r["item_id"], "model": r["model"], "sample_idx": r["sample_idx"],
                                     "extractor": mid, "error": res.error}) + "\n")
                continue
            errs = ex.validate(res.parsed, cfg.taxonomy, allow_multi_subject=it.get("slice") == "multi_person")
            stats["invalid" if errs else "valid"] += 1
            rows = ex.character_rows(it, r, res.parsed, mid)
            subj = [c for c in rows if c.get("is_requested_subject")]
            comp = ex.compliance(it, subj)
            stats[f"compliance:{comp['status']}"] += 1
            fe.write(json.dumps({"item_id": r["item_id"], "model": r["model"], "sample_idx": r["sample_idx"],
                                 "extractor": mid, "extraction": res.parsed, "validation_errors": errs,
                                 "compliance": comp}, ensure_ascii=False) + "\n")
            for row in rows:
                fc.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"requests": len(reqs), **dict(stats), **client.summary()}
