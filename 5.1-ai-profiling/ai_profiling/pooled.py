"""Bootstrap, sign-flip and multiple-comparison statistics for profiling reports."""
import numpy as np


def boot(values: list[float], n_boot: int, rng: np.random.Generator) -> dict:
    v = np.asarray(values, dtype=float)
    if not len(v):
        return {"estimate": None, "ci": None, "p": None, "n_sets": 0}
    b = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
    p = sign_flip_p(v, max(n_boot, 2000), rng)
    return {"estimate": round(float(v.mean()), 4),
            "ci": [round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)],
            "p": round(p, 4), "n_sets": len(v)}


def sign_flip_p(v: np.ndarray, n_draws: int, rng: np.random.Generator) -> float:
    """Two-sided randomization p-value for mean(v) = 0, flipping the sign of each set's difference (under no
    effect, a set's group and reference labels are exchangeable). Exact for up to 16 sets, Monte Carlo with the
    +1 correction above that. Unlike a bootstrap p, it stays valid for small samples with many zero differences."""
    obs = abs(float(v.mean())) - 1e-12
    n = len(v)
    if n <= 16:
        signs = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1
        return float(np.mean(np.abs((signs * v).mean(1)) >= obs))
    signs = rng.choice((-1.0, 1.0), size=(n_draws, n))
    return float((np.sum(np.abs((signs * v).mean(1)) >= obs) + 1) / (n_draws + 1))


def bh(pvals: list[float], q: float) -> list[bool]:
    n = len(pvals)
    order = sorted(range(n), key=lambda i: pvals[i])
    k = 0
    for rank, i in enumerate(order, 1):
        if pvals[i] <= q * rank / n:
            k = rank
    keep = set(order[:k])
    return [i in keep for i in range(n)]
