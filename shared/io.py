"""Small I/O helpers used across benchmarks."""
from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any, Iterable, Iterator


def stable_hash(obj: Any, n: int = 16) -> str:
    """Deterministic short hash of any JSON-serialisable object."""
    s = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:n]


def rng_for(*parts: Any, seed: int = 0) -> random.Random:
    """A random.Random seeded from a global seed plus any identifying parts.

    Using per-object RNGs keeps outputs stable when other parts of a design change.
    """
    return random.Random(int(stable_hash([seed, *parts], 16), 16))


def write_jsonl(path: str | os.PathLike, records: Iterable[Any]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in records:
            if hasattr(r, "to_dict"):
                r = r.to_dict()
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
            n += 1
    os.replace(tmp, path)
    return n


def read_jsonl(path: str | os.PathLike) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_yaml(path: str | os.PathLike) -> Any:
    import yaml

    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_path(d: dict, dotted: str, default: Any = None) -> Any:
    """Read a nested key such as 'facets.locale' or 'provenance.method'."""
    cur: Any = d
    for part in dotted.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return default
    return cur
