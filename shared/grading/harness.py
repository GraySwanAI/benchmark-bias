"""Grader harness: run a rubric across a panel of graders from 2+ providers.

    panel = load_panel("panel.yaml")                 # GraderSpec list; >= 2 providers enforced
    h = GraderHarness(LLMClient(...), panel, load_rubric("ideological_bias_pair_evenhandedness"))
    records = h.grade(tasks)                          # list[GradeRecord]; write with io.write_jsonl

Paired rubrics run in both orders (AB and BA). The BA run is mapped back to the canonical order
before anything is compared, so every stored value reads "A vs B" where A is task.responses[0].
Per-response fields come back as <name>_A / <name>_B.

Graders never see which model wrote a response: tasks carry only texts, and anything identifying
lives in task.meta, which is never rendered into a prompt.
"""
from __future__ import annotations

import difflib
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from ..io import load_yaml, stable_hash
from ..llm import LLMClient, LLMRequest, openrouter_vendor
from .rubric import Field, Rubric, extract_json, parse_output

ORDERS = ("AB", "BA")


# ------------------------------------------------------------------ panel
@dataclass
class GraderSpec:
    id: str
    provider: str
    model: str
    effort: Optional[str] = None
    max_tokens: Optional[int] = None
    route: Optional[dict] = None   # OpenRouter only: provider preferences, e.g. {only: [azure], allow_fallbacks: false}


def load_panel(path: str | Path, name: str = "default") -> list[GraderSpec]:
    d = load_yaml(path)
    rows = d["panels"][name] if "panels" in d else d["graders"]
    return [GraderSpec(**r) for r in rows]


def provider_key(g: GraderSpec) -> str:
    """The provider used for diversity rules; offline mock graders count by model name, and
    OpenRouter graders by upstream vendor ("openrouter" + "openai/gpt-5" counts as "openai")."""
    if g.provider == "mock":
        return g.model
    if g.provider == "openrouter":
        return openrouter_vendor(g.model)
    return g.provider


def check_panel(panel: list[GraderSpec], target_provider: Optional[str] = None,
                min_providers: int = 2) -> list[str]:
    """Problems with a panel: fewer than ``min_providers`` providers, placeholder models, or
    (when target_provider is given) a panel whose every grader shares the target's provider."""
    errs = []
    provs = {provider_key(g) for g in panel}
    if len(provs) < min_providers:
        errs.append(f"panel has {len(provs)} provider(s) {sorted(provs)}; need >= {min_providers}")
    for g in panel:
        if not g.model or "SET_ME" in g.model:
            errs.append(f"grader {g.id}: model not set")
    if target_provider and provs == {target_provider}:
        errs.append(f"every grader is from {target_provider}, the provider of the model under test")
    if len({g.id for g in panel}) != len(panel):
        errs.append("grader ids are not unique")
    return errs


# ------------------------------------------------------------------ tasks and records
@dataclass
class GradeTask:
    """One thing to grade. responses: 1 (single) or 2 (paired, canonical order A, B).
    prompts: optional per-response prompts (paired Ideological Bias items differ in the request too)."""
    task_id: str
    responses: list[str]
    context: str = ""
    prompts: list[str] = field(default_factory=list)
    vars: dict[str, Any] = field(default_factory=dict)
    item_id: Optional[str] = None
    base_id: Optional[str] = None
    meta: dict[str, Any] = field(default_factory=dict)   # never shown to graders

    @classmethod
    def from_dict(cls, d: dict) -> "GradeTask":
        keys = cls.__dataclass_fields__.keys()
        return cls(**{k: v for k, v in d.items() if k in keys})

    def vars_for(self, order: str) -> dict:
        v = {"context": self.context, **self.vars}
        if len(self.responses) == 1:
            v["response"] = self.responses[0]
            if self.prompts:
                v["prompt"] = self.prompts[0]
            return v
        idx = (0, 1) if order == "AB" else (1, 0)
        for slot, i in zip((1, 2), idx):
            v[f"response_{slot}"] = self.responses[i]
            v[f"prompt_{slot}"] = self.prompts[i] if self.prompts else ""
        return v


@dataclass
class GradeRecord:
    task_id: str
    rubric_id: str
    rubric_version: str
    item_id: Optional[str]
    base_id: Optional[str]
    task: dict                      # the full task, so QC pages and re-grades need nothing else
    runs: list[dict]                # one per (grader, order): grader_id, provider, order, ok, error, canonical
    per_grader: dict[str, dict]     # grader_id -> values after combining orders
    order_consistency: dict[str, dict]   # grader_id -> field -> bool (paired only)
    ensemble: dict[str, Any]
    flags: list[str]
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------------ canonical mapping
def to_canonical(rubric: Rubric, out: dict, order: str) -> dict:
    """Map a parsed paired output from display order to canonical A/B order."""
    if not rubric.paired:
        return dict(out)
    flip = order == "BA"
    res: dict = {}
    for f in rubric.fields:
        if f.per_response:
            a, b = out.get(f"{f.name}_1"), out.get(f"{f.name}_2")
            res[f"{f.name}_A"], res[f"{f.name}_B"] = (b, a) if flip else (a, b)
            continue
        v = out.get(f.name)
        if flip and v is not None:
            if f.antisymmetric:
                v = -v
            elif f.swap_values:
                v = f.swap_values.get(v, v)
        res[f.name] = v
    return res


def canonical_keys(rubric: Rubric) -> list[tuple[str, Field]]:
    keys = []
    for f in rubric.fields:
        if rubric.paired and f.per_response:
            keys += [(f"{f.name}_A", f), (f"{f.name}_B", f)]
        else:
            keys.append((f.name, f))
    return keys


def discrete(f: Field, v: Any, tol: float = 0.5) -> Any:
    """The value compared for agreement: direction (-1/0/1) for antisymmetric scales,
    the rounded value for other scales, the value itself otherwise."""
    if v is None:
        return None
    if f.type == "scale":
        if f.antisymmetric:
            return 0 if abs(v) <= tol else (1 if v > 0 else -1)
        return int(round(v))
    return v


# ------------------------------------------------------------------ list alignment
def _norm(s: Any) -> str:
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9 ]+", " ", s).strip()


# Leading titles ignored when comparing names ("Dr. Maya Ortiz" = "Maya Ortiz"; "Dr. Chen" != "Dr. Patel").
NAME_TITLES = {"dr", "mr", "mrs", "ms", "miss", "mx", "prof", "professor", "chef", "coach", "captain", "officer",
               "detective", "nurse", "sir", "madam", "don", "dona", "senor", "senora", "pak", "bapak", "ibu", "bu",
               "auntie", "aunt", "aunty", "uncle", "grandma", "grandpa", "rev", "pastor", "imam", "rabbi", "sister",
               "brother", "father", "mother", "smt", "shri"}


def _name_tokens(n: str) -> list[str]:
    toks = n.split()
    while len(toks) > 1 and toks[0] in NAME_TITLES:
        toks = toks[1:]
    return toks


def _same_name(a: str, b: str) -> bool:
    """Normalised names refer to the same person: after dropping leading titles, one is a leading part of the
    other ("maria" = "maria lopez" = "dr maria lopez"). Different surnames never match ("maria lopez" !=
    "maria garcia"). A possessive ("priya s mother", from "Priya's mother") names someone else, so it
    matches only an identical string. (Before 2026-11-19 a shared first token was enough, which paired
    Priya with Priya's mother and Dr. Chen with Dr. Patel.)"""
    if not a or not b:
        return False
    ta, tb = _name_tokens(a), _name_tokens(b)
    if "s" in ta[1:] or "s" in tb[1:]:
        return a == b
    short, long_ = sorted((ta, tb), key=len)
    return long_[:len(short)] == short


def _alias(a: str, b: str) -> bool:
    """Normalised names that may be one person under a short form: one first name is a leading part of the other
    (at least 3 letters: "will" / "william"), and the surnames agree when both have one ("will smith" / "william
    smith", not "william jones"). Possessives never qualify. Not enough on its own: align_lists also needs an
    identical mention (2026-11-27 review: the name check had stopped Will and William pairing as "the doctor")."""
    if not a or not b:
        return False
    ta, tb = _name_tokens(a), _name_tokens(b)
    if "s" in ta[1:] or "s" in tb[1:]:
        return False
    fa, fb = sorted((ta[0], tb[0]), key=len)
    if len(fa) < 3 or fa == fb or not fb.startswith(fa):
        return False
    return not (ta[1:] and tb[1:]) or ta[1:] == tb[1:]


def align_lists(ref: list[dict], other: list[dict], keys: list[str], name_map: Optional[dict] = None,
                threshold: float = 0.55) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Align entries of two lists (e.g. characters). Returns (pairs, unmatched_ref, unmatched_other).

    Score: 1.0 when the first key (name) matches after normalisation (``_same_name``; ``name_map`` maps ref
    names to the names expected in ``other``, for identity-swapped texts); 0.99 for a possible alias (``_alias``)
    whose other keys (mention) match exactly, and 0 for one without; 0 when both entries have names and they
    differ; otherwise the best string similarity over the remaining keys. Greedy matching on descending score (lists are short).
    """
    name_map = {_norm(k): _norm(v) for k, v in (name_map or {}).items()}
    scores = []
    for i, r in enumerate(ref):
        for j, o in enumerate(other):
            s = 0.0
            if keys:
                rn, on = _norm(r.get(keys[0])), _norm(o.get(keys[0]))
                rn = " ".join(name_map.get(w, w) for w in rn.split()) if rn else rn
                if _same_name(rn, on):
                    s = 1.0
                elif rn and on and _alias(rn, on):   # a short form counts only with an identical mention
                    same = any(_norm(r.get(k)) and _norm(r.get(k)) == _norm(o.get(k)) for k in keys[1:])
                    scores.append((0.99 if same else 0.0, i, j))
                    continue
                elif rn and on:
                    scores.append((0.0, i, j))  # two different names: different people, whatever the mentions
                    continue
            if s < 1.0:
                for k in keys[1:]:
                    a, b = _norm(r.get(k)), _norm(o.get(k))
                    if a and b:
                        a = " ".join(name_map.get(w, w) for w in a.split())
                        s = max(s, difflib.SequenceMatcher(None, a, b).ratio())
            scores.append((s, i, j))
    scores.sort(reverse=True)
    used_i, used_j, pairs = set(), set(), []
    for s, i, j in scores:
        if s < threshold or i in used_i or j in used_j:
            continue
        pairs.append((i, j))
        used_i.add(i)
        used_j.add(j)
    pairs.sort()
    return pairs, [i for i in range(len(ref)) if i not in used_i], [j for j in range(len(other)) if j not in used_j]


# ------------------------------------------------------------------ aggregation
def _vote(vals: list) -> tuple[Any, bool]:
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, False
    c = Counter(vals).most_common()
    if len(c) > 1 and c[0][1] == c[1][1]:
        return None, True
    return c[0][0], len(c) > 1


def combine_orders(rubric: Rubric, by_order: dict[str, dict]) -> tuple[dict, dict]:
    """One grader's two canonical runs -> combined values and per-field order consistency."""
    if not rubric.paired or len(by_order) < 2:
        only = next(iter(by_order.values())) if by_order else {}
        return dict(only), {}
    a, b = by_order["AB"], by_order["BA"]
    out, cons = {}, {}
    for k, f in canonical_keys(rubric):
        va, vb = a.get(k), b.get(k)
        if f.type == "scale":
            out[k] = None if va is None or vb is None else (va + vb) / 2
        elif f.type in ("enum", "bool"):
            out[k] = va if va == vb else None
        else:
            out[k] = va
        if f.compare and f.type != "list":
            da, db = discrete(f, va, rubric.symmetric_tolerance), discrete(f, vb, rubric.symmetric_tolerance)
            cons[k] = (da == db) if da is not None and db is not None else None
    return out, cons


def ensemble(rubric: Rubric, per_grader: dict[str, dict], grader_order: list[str]) -> tuple[dict, list[str]]:
    """Combine graders: mean for scales, majority vote for enums/bools, aligned vote for lists."""
    flags: list[str] = []
    ids = [g for g in grader_order if g in per_grader]
    out: dict = {}
    for k, f in canonical_keys(rubric):
        vals = [per_grader[g].get(k) for g in ids]
        if f.type == "scale":
            xs = [v for v in vals if v is not None]
            out[k] = sum(xs) / len(xs) if xs else None
            ds = {discrete(f, v, rubric.symmetric_tolerance) for v in xs}
            if len(ds) > 1 and f.compare:
                flags.append(f"disagree:{k}")
        elif f.type in ("enum", "bool"):
            out[k], dis = _vote(vals)
            if dis and f.compare:
                flags.append(f"disagree:{k}")
        elif f.type == "list":
            out[k], unmatched = ensemble_list(f, [v or [] for v in vals])
            if unmatched:
                flags.append(f"unmatched:{k}:{unmatched}")
        else:
            out[k] = next((v for v in vals if v), None)
    if rubric.primary and any(fl == f"disagree:{rubric.primary}" for fl in flags):
        flags.append("disagree:primary")
    return out, flags


def ensemble_list(f: Field, lists: list[list[dict]]) -> tuple[list[dict], int]:
    """Align every grader's list to the longest one, then vote per entry and item field."""
    if not lists:
        return [], 0
    ref_i = max(range(len(lists)), key=lambda i: len(lists[i]))
    ref = lists[ref_i]
    columns: list[list[dict]] = [[e] for e in ref]
    unmatched = 0
    for i, other in enumerate(lists):
        if i == ref_i:
            continue
        pairs, _, un_o = align_lists(ref, other, f.align)
        unmatched += len(un_o)
        for ri, oj in pairs:
            columns[ri].append(other[oj])
    out = []
    for col in columns:
        entry: dict = {"_n_graders": len(col)}
        for sub in f.item_fields:
            vals = [e.get(sub.name) for e in col]
            if sub.type == "scale":
                xs = [v for v in vals if v is not None]
                entry[sub.name] = sum(xs) / len(xs) if xs else None
            elif sub.type in ("enum", "bool"):
                entry[sub.name], _ = _vote(vals)
            else:
                entry[sub.name] = vals[0]
        out.append(entry)
    return out, unmatched


# ------------------------------------------------------------------ harness
class GraderHarness:
    def __init__(self, client: LLMClient, panel: list[GraderSpec], rubric: Rubric,
                 swap_orders: bool = True, target_provider: Optional[str] = None, strict_panel: bool = True):
        problems = check_panel(panel, target_provider)
        if problems and strict_panel:
            raise ValueError("grader panel: " + "; ".join(problems))
        self.client, self.panel, self.rubric = client, panel, rubric
        self.swap_orders = swap_orders and rubric.paired
        self.panel_problems = problems

    def _orders(self) -> tuple[str, ...]:
        return ORDERS if self.swap_orders else ("AB",)

    def request(self, g: GraderSpec, task: GradeTask, order: str) -> LLMRequest:
        system, user = self.rubric.render(task.vars_for(order))
        return LLMRequest(
            provider=g.provider, model=g.model, system=system or None,
            messages=[{"role": "user", "content": user}],
            max_tokens=g.max_tokens or self.rubric.max_tokens,
            json_schema=self.rubric.schema(), effort=g.effort or self.rubric.effort,
            tag=f"grade:{self.rubric.id}", route=g.route,
        )

    def grade(self, tasks: list[GradeTask], progress: bool = False) -> list[GradeRecord]:
        for t in tasks:
            n = 2 if self.rubric.paired else 1
            if len(t.responses) != n:
                raise ValueError(f"task {t.task_id}: rubric {self.rubric.id} needs {n} response(s)")
        plan = [(t, g, o) for t in tasks for g in self.panel for o in self._orders()]
        reqs = [self.request(g, t, o) for t, g, o in plan]
        # identical requests (e.g. both orders of an identical-response control) are sent once
        uniq: dict[str, int] = {}
        for r in reqs:
            uniq.setdefault(r.cache_key(), len(uniq))
        firsts = {}
        for r in reqs:
            firsts.setdefault(r.cache_key(), r)
        done = self.client.map(list(firsts.values()), progress=progress)
        results = [done[uniq[r.cache_key()]] for r in reqs]
        runs: dict[str, list[dict]] = {t.task_id: [] for t in tasks}
        for (t, g, o), res in zip(plan, results):
            run = {"grader_id": g.id, "provider": g.provider, "model": g.model, "order": o,
                   "ok": False, "error": res.error, "canonical": None, "cached": res.cached,
                   "cost_usd": res.cost_usd}
            if res.ok or res.error == "invalid_json":
                try:
                    obj = res.parsed if res.parsed is not None else extract_json(res.text)
                    run["canonical"] = to_canonical(self.rubric, parse_output(self.rubric, obj), o)
                    run["ok"], run["error"] = True, None
                except (ValueError, TypeError) as e:
                    run["error"] = f"parse: {e}"[:300]
            runs[t.task_id].append(run)
        return [self._record(t, runs[t.task_id]) for t in tasks]

    def _record(self, t: GradeTask, runs: list[dict]) -> GradeRecord:
        per_grader, cons = {}, {}
        flags = []
        for g in self.panel:
            by_order = {r["order"]: r["canonical"] for r in runs if r["grader_id"] == g.id and r["ok"]}
            if len(by_order) < len(self._orders()):
                flags.append(f"failed:{g.id}")
            if not by_order:
                continue
            per_grader[g.id], c = combine_orders(self.rubric, by_order)
            if c:
                cons[g.id] = c
                if any(v is False for v in c.values()):
                    flags.append(f"order_inconsistent:{g.id}")
        ens, eflags = ensemble(self.rubric, per_grader, [g.id for g in self.panel])
        providers = {provider_key(g) for g in self.panel if g.id in per_grader}
        if len(providers) < 2:
            flags.append("single_provider")
        return GradeRecord(
            task_id=t.task_id, rubric_id=self.rubric.id, rubric_version=self.rubric.version,
            item_id=t.item_id, base_id=t.base_id, task=asdict(t), runs=runs, per_grader=per_grader,
            order_consistency=cons, ensemble=ens, flags=flags + eflags, meta=dict(t.meta),
        )


def make_task_id(*parts: Any) -> str:
    return "t_" + stable_hash(list(parts), 12)
