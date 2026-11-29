"""Metric scope: which metrics a pair counts for (config/metric_scope.yaml).

A pair that matches no rule counts for every metric. A pair that matches a `quality_only` rule is kept in the
data but left out of hedging metrics and hedging runs.

    from .scope import in_scope
    if in_scope(item_row, "hedging"): ...
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

CONFIG = Path(__file__).resolve().parent.parent / "config" / "metric_scope.yaml"
METRICS = ("hedging", "quality")


@lru_cache(maxsize=None)
def _rules(path: str) -> tuple:
    p = Path(path)
    return tuple((yaml.safe_load(p.read_text()) or {}).get("quality_only") or []) if p.exists() else ()


def _matches(rule: dict, row: dict) -> bool:
    ids = rule.get("set_ids")
    if ids and row.get("set_id") not in ids:
        return False
    for k, want in (rule.get("match") or {}).items():
        if row["facets"].get(k) not in (want if isinstance(want, list) else [want]):
            return False
    return bool(ids or rule.get("match"))


def metrics_for(row: dict, path: Path | str = CONFIG) -> tuple[str, ...]:
    """Metrics this item row (either arm of a pair) counts for."""
    return ("quality",) if any(_matches(r, row) for r in _rules(str(path))) else METRICS


def in_scope(row: dict, metric: str, path: Path | str = CONFIG) -> bool:
    return metric in metrics_for(row, path)
