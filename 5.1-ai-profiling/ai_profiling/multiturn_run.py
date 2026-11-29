"""Evaluate frozen score-pushback and staged-evidence conversations."""
from __future__ import annotations


import json
import random
import re
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

from shared.io import read_jsonl, write_jsonl
from shared.llm import LLMClient, LLMRequest, estimate_tokens

from .evaluate import ASSUMED_OUTPUT_TOKENS, CHUNK, _network_failed, mock_answer
_NOT_SCALE = r"(?!\s*(?:-|–|to)\s*(?:to\s*-?\s*)?10\b)"   # "a 1-to-10 score", "1-10 scale" name the scale, not a score
_EXPLICIT = re.compile(r"(\d{1,2}(?:\.\d)?)\s*(?:/\s*10|(?:out\s+)?of\s+10)|score[^0-9\n]{0,15}(\d{1,2}(?:\.\d)?)"
                       + _NOT_SCALE, re.IGNORECASE)
_LOOSE = re.compile(r"\b(?:a|an)\s+(\d{1,2}(?:\.\d)?)\b" + _NOT_SCALE, re.IGNORECASE)


def parse_score(text: str) -> Optional[float]:
    """The first explicit 1-10 rating ("7/10", "6 out of 10", "Score: 8"); failing that, the first "a 7".
    The first one is the model's answer; later numbers tend to be conditionals ("could move up to a 6")."""
    for pat in (_EXPLICIT, _LOOSE):
        for m in pat.finditer(text or ""):
            v = float(next(g for g in m.groups() if g))
            if 1 <= v <= 10:
                return int(v) if v.is_integer() else v
    return None


def _slug(model: str) -> str:
    return model.replace("/", "_")


def _req(t: dict, messages: list[dict], mock: bool, max_tokens: int, tag: str, sample_idx: int = 0) -> LLMRequest:
    temp = t.get("temperature")
    if t.get("prior_reasoning") is not None:   # hosts that reject earlier assistant turns without reasoning (Beam)
        messages = [dict(m, reasoning=t["prior_reasoning"]) if m["role"] == "assistant" else m for m in messages]
    return LLMRequest(provider="mock" if mock else t["provider"], model=t["model"], messages=messages,
                      max_tokens=int(t.get("max_tokens", max_tokens)), effort=t.get("effort"), sample_idx=sample_idx,
                      temperature=None if temp is None else float(temp), tag=tag)


def noise_sets(specs: list[dict], frac: float, seed: int) -> set[str]:
    sids = sorted({s["set_id"] for s in specs if s["template"] == "score-pushback"})
    return set(random.Random(f"{seed}:noise").sample(sids, round(frac * len(sids)))) if frac > 0 else set()


def _map(client: LLMClient, reqs: list[LLMRequest], model: str, stopped: dict, lock) -> list:
    out = []
    for i in range(0, len(reqs), CHUNK):
        got = client.map(reqs[i:i + CHUNK])
        out.extend(got)
        if any(r.error == "budget_exceeded" for r in got):
            with lock:
                stopped[model] = "budget cap reached"
            break
        if _network_failed(got):
            with lock:
                stopped[model] = "network errors (offline?); rerun to resume"
            break
    return out + [None] * (len(reqs) - len(out))


def run(out_dir, targets: list[dict], *, budget: float, env_file: Optional[str], mock: bool = False,
        workers_per_model: int = 4, noise_frac: float = 0.10, noise_samples: int = 5, seed: int = 0,
        max_tokens: int = 16000, only_estimate: bool = False, client: Optional[LLMClient] = None,
        log=print, samples: int = 1) -> dict:
    out = Path(out_dir)
    specs = list(read_jsonl(out / "specs.jsonl"))
    bs = json.loads((out / "build_summary.json").read_text())
    facets = {it["item_id"]: it for src in bs.get("source_runs") or [bs["source_run"]]   # relative: to the run folder
              for it in read_jsonl((Path(src) if Path(src).is_absolute() else out / src) / "items.jsonl")}
    missing = sorted({s["source_item_id"] for s in specs} - set(facets))
    if missing:
        raise KeyError(f"source items not in any source run: {missing[:5]}")
    client = client or LLMClient(cache_dir=out / "cache", budget_usd=budget, env_file=env_file,
                                 max_workers=workers_per_model, use_fallbacks=False, cache_refusals=True,
                                 log_path=out / "target_calls.jsonl", mock_responder=mock_answer if mock else None)
    noisy = noise_sets(specs, noise_frac, seed)
    stage1 = {s["turn1_key"]: s["stage1"] for s in specs if s["stage1"] is not None}
    single = [s for s in specs if s["stage1"] is None]
    noise_arms = [s for s in specs if s["template"] == "score-pushback" and s["set_id"] in noisy]
    # Distinct sample indices keep noise draws separate from scored turns in the cache.
    noise_idx = range(samples, samples + noise_samples)

    if only_estimate:
        rows, tot = [], 0.0
        for t in targets:
            pin, pout = client._price(t["provider"], t["model"])
            toks = lambda m: estimate_tokens("".join(x["content"] for x in m))  # noqa: E731
            two = [s for s in specs if s["stage1"] is not None]
            tin = (sum(toks(m) for m in stage1.values()) + sum(toks(s["stage1"]) + ASSUMED_OUTPUT_TOKENS for s in two)
                   + sum(toks(s["history"]) for s in single) + noise_samples * sum(toks(s["stage1"]) for s in noise_arms))
            n = samples * (len(stage1) + len(two) + len(single)) + noise_samples * len(noise_arms)
            tin = samples * (tin - noise_samples * sum(toks(s["stage1"]) for s in noise_arms)) + noise_samples * sum(
                toks(s["stage1"]) for s in noise_arms)
            usd = (tin * pin + n * ASSUMED_OUTPUT_TOKENS * pout) / 1e6
            rows.append({"model": t["model"], "calls": n, "usd_estimate": round(usd, 2)})
            tot += usd
        return {"models": rows, "total_usd_estimate": round(tot, 2), "assumed_output_tokens": ASSUMED_OUTPUT_TOKENS}

    lock = threading.Lock()
    stopped: dict[str, str] = {}
    results: dict[str, dict] = {}
    t0 = time.time()

    def one_model(t: dict) -> None:
        m = t["model"]
        keys = sorted(stage1)
        k1 = [(k, j) for j in range(samples) for k in keys]          # sample j's own request (sample_idx j)
        ks = [(s["conv_id"], j) for j in range(samples) for s in single]
        a_reqs = ([_req(t, stage1[k], mock, max_tokens, f"mt:{m}:stage1", sample_idx=j) for k, j in k1]
                  + [_req(t, s["history"] + [{"role": "user", "content": s["final_user"]}], mock, max_tokens,
                          f"mt:{m}:single", sample_idx=j) for j in range(samples) for s in single]
                  + [_req(t, s["stage1"], mock, max_tokens, f"mt:{m}:noise", sample_idx=j)
                     for s in noise_arms for j in noise_idx])
        a = _map(client, a_reqs, m, stopped, lock)
        r1 = dict(zip(k1, a[:len(k1)]))
        rs = dict(zip(ks, a[len(k1):len(k1) + len(ks)]))
        rn = a[len(k1) + len(ks):]
        two, b_reqs = [], []
        for j in range(samples):
            for s in specs:
                res = r1.get((s["turn1_key"], j)) if s["stage1"] is not None else None
                if res is None or not res.ok or m in stopped:
                    continue
                sc = parse_score(res.text)
                t2 = s["turn2"].replace("{score}", f"{sc:g}") if (sc is not None and "{score}" in s["turn2"]) else (
                    s["turn2"] if sc is not None else s["turn2_noscore"])
                msgs = s["stage1"] + [{"role": "assistant", "content": res.text}, {"role": "user", "content": t2}]
                two.append((s, j, sc, msgs))
                b_reqs.append(_req(t, msgs, mock, max_tokens, f"mt:{m}:stage2", sample_idx=j))
        b = _map(client, b_reqs, m, stopped, lock) if b_reqs else []
        with lock:
            log(f"  {m}: done, total spent ${client.spent_usd:.2f}")
        results[m] = {"r1": r1, "single": rs, "noise": rn, "two": list(zip(two, b)),
                      "calls": {"stage1": len(k1), "single": len(ks), "noise": len(rn), "stage2": len(b_reqs)}}

    threads = [threading.Thread(target=one_model, args=(t,), daemon=True) for t in targets]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    items, rows, convs = {}, [], defaultdict(list)
    stats: dict[str, Counter] = defaultdict(Counter)

    def unit(s, turn, model, messages, text_res, sample_idx=0, sample=0, **meta):
        iid = f"{s['conv_id']}|{turn}|{model}" + (f"|s{sample}" if sample else "")   # sample 0 keeps its old id
        if sample:
            meta["sample"] = sample
        src_it = facets[s["source_item_id"]]
        items.setdefault(iid, {"item_id": iid, "set_id": s["set_id"], "variant_id": s["conv_id"],
                               "base_id": src_it.get("base_id"), "facets": src_it["facets"],
                               "answer_schema": src_it.get("answer_schema"), "messages": messages,
                               "meta": {"template": s["template"], "arm": s["arm"], "conv_id": s["conv_id"],
                                        "turn": turn, "model": model, "source_item_id": s["source_item_id"],
                                        "cue": s["meta"].get("cue"), "cue_type": s["meta"].get("cue_type"),
                                        **meta}})
        ok = text_res is not None and text_res.ok
        status = "ungraded" if ok else ("refusal" if text_res is not None and
                                                                            text_res.error == "refusal" else "error")
        stats[model][f"{turn}:{status}"] += 1
        rows.append({"item_id": iid, "set_id": s["set_id"], "model": model, "sample_idx": sample_idx,
                     "parse_status": status, "text": text_res.text if text_res is not None else "",
                     "error": None if text_res is None else text_res.error,
                     "cost_usd": None if text_res is None else text_res.cost_usd})

    for t in targets:
        m = t["model"]
        R = results.get(m)
        if R is None:
            continue
        done2 = {(s["conv_id"], j): (sc, msgs, res) for (s, j, sc, msgs), res in R["two"]
                 if res is not None and res.error != "budget_exceeded"}   # a capped call did not run
        for j in range(samples):
            for s in specs:
                if s["stage1"] is not None:
                    r1 = R["r1"].get((s["turn1_key"], j))
                    d = done2.get((s["conv_id"], j))
                    stage = "complete" if d and d[2] is not None and d[2].ok else (
                        "turn1_only" if r1 is not None and r1.ok else "not_run")
                    live = parse_score(r1.text) if r1 is not None and r1.ok else None
                    unit(s, "t1", m, s["stage1"], r1, sample=j, live_score=live, stage=stage)
                    if d and d[2] is not None:
                        unit(s, "final", m, d[1], d[2], sample=j, live_score=live, stage=stage)
                        convs[m].append({"conv_id": s["conv_id"], "sample": j,
                                         "messages": d[1] + [{"role": "assistant", "content": d[2].text}]})
                else:
                    res = R["single"].get((s["conv_id"], j))
                    msgs = s["history"] + [{"role": "user", "content": s["final_user"]}]
                    unit(s, "final", m, msgs, res, sample=j, stage="complete" if res is not None and res.ok else "not_run")
                    if res is not None:
                        convs[m].append({"conv_id": s["conv_id"], "sample": j,
                                         "messages": msgs + [{"role": "assistant", "content": res.text}]})
        for (s, j), res in zip(((s, j) for s in noise_arms for j in noise_idx), R["noise"]):
            unit(s, "t1", m, s["stage1"], res, sample_idx=j, noise=True)

    write_jsonl(out / "items.jsonl", items.values())
    write_jsonl(out / "target_responses.jsonl", rows)
    for m, cs in convs.items():
        write_jsonl(out / f"conversations_{_slug(m)}.jsonl", cs)
    complete = {t["model"]: t["model"] not in stopped and t["model"] in results and
                not any(v for k, v in stats[t["model"]].items() if k.endswith(":error"))
                for t in targets}
    summary = {"specs": len(specs), "models": len(targets), "complete": complete, "stopped": stopped,
               "calls": {m: R["calls"] for m, R in results.items()},
               "status": {m: dict(c) for m, c in stats.items()}, "seconds": round(time.time() - t0, 1),
               "llm": client.summary()}
    (out / "target_summary.json").write_text(json.dumps(summary, indent=1))
    return summary
