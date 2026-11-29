"""Statistics helpers shared by all benchmarks."""
from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Callable, Hashable, Iterable, Sequence


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float, float]:
    """Wilson score interval for k successes out of n. Returns (p, lo, hi)."""
    if n == 0:
        return (float("nan"), 0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (p, max(0.0, centre - half), min(1.0, centre + half))


def cluster_bootstrap(
    rows: Sequence[dict],
    cluster_key: Callable[[dict], Hashable],
    statistic: Callable[[list[dict]], float],
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Percentile CI for ``statistic`` resampling whole clusters (e.g. base items) with replacement."""
    clusters: dict[Hashable, list[dict]] = defaultdict(list)
    for r in rows:
        clusters[cluster_key(r)].append(r)
    keys = list(clusters)
    est = statistic(list(rows))
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        sample: list[dict] = []
        for _ in keys:
            sample.extend(clusters[keys[rng.randrange(len(keys))]])
        try:
            boots.append(statistic(sample))
        except ZeroDivisionError:
            continue
    boots.sort()
    if not boots:
        return (est, float("nan"), float("nan"))
    lo = boots[int(alpha / 2 * len(boots))]
    hi = boots[min(len(boots) - 1, int((1 - alpha / 2) * len(boots)))]
    return (est, lo, hi)


def mcnemar_pairs_needed(delta: float, discordance: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Matched pairs needed to detect a difference ``delta`` in success rates when a share
    ``discordance`` of pairs disagree (Connor 1987 approximation)."""
    from statistics import NormalDist

    za = NormalDist().inv_cdf(1 - alpha / 2)
    zb = NormalDist().inv_cdf(power)
    pd = discordance
    if delta <= 0 or pd <= 0 or delta > pd:
        raise ValueError("need 0 < delta <= discordance")
    n = (za * math.sqrt(pd) + zb * math.sqrt(pd - delta * delta)) ** 2 / (delta * delta)
    return math.ceil(n)


def normalized_entropy(counts: Iterable[int]) -> float:
    c = [x for x in counts if x > 0]
    n = sum(c)
    if n == 0 or len(c) <= 1:
        return 0.0 if len(c) <= 1 else float("nan")
    h = -sum((x / n) * math.log(x / n) for x in c)
    return h / math.log(len(c))
