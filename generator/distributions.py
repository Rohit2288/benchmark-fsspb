"""Item distribution generators."""

from __future__ import annotations
import math
from typing import List
import numpy as np


def generate_uniform(n, rng, M=1000):
    return rng.integers(1, M + 1, size=n).tolist()


def generate_geometric(n, rng, M=1000, r=0.85):
    base = [int(math.floor(M * (r ** i))) for i in range(n)]
    noise = rng.integers(-2, 3, size=n)
    items = [max(1, base[i] + int(noise[i])) for i in range(n)]
    rng.shuffle(items)
    return items


def generate_bimodal(n, rng):
    n_small = n // 2
    n_large = n - n_small
    small = rng.integers(1, 51, size=n_small)
    large = rng.integers(500, 1001, size=n_large)
    items = np.concatenate([small, large]).tolist()
    rng.shuffle(items)
    return [int(x) for x in items]


def generate_heavy_tail(n, rng, alpha=1.5, M=1000):
    raw = rng.pareto(alpha, size=n) + 1.0
    items = np.clip(np.floor(raw * 100.0), 1, M).astype(int).tolist()
    return [int(x) for x in items]


def _next_prime(x):
    n = x + 1
    while True:
        if n < 4:
            if n in (2, 3): return n
            n += 1; continue
        if n % 2 == 0:
            n += 1; continue
        is_prime = True
        f = 3
        while f * f <= n:
            if n % f == 0:
                is_prime = False; break
            f += 2
        if is_prime: return n
        n += 2


def generate_hard_ssp(n, rng):
    if n > 200:
        raise ValueError(f"hard_ssp capped at n=200, got {n}")
    base = [1]
    for _ in range(n - 1):
        s = sum(base)
        bump = int(rng.integers(1, base[-1] + 1))
        base.append(s + bump)
    p = _next_prime(2 * base[-1])
    w = int(rng.integers(2, p))
    while w % p == 0:
        w = int(rng.integers(2, p))
    items = [(b * w) % p for b in base]
    items = [max(1, x) for x in items]
    rng.shuffle(items)
    return items


_DISTRIBUTIONS = {
    "uniform": generate_uniform,
    "geometric": generate_geometric,
    "bimodal": generate_bimodal,
    "heavy_tail": generate_heavy_tail,
    "hard_ssp": generate_hard_ssp,
}


def generate_items(n, distribution, rng):
    if distribution not in _DISTRIBUTIONS:
        raise ValueError(f"Unknown distribution {distribution}")
    return _DISTRIBUTIONS[distribution](n, rng)


DISTRIBUTION_NAMES = sorted(_DISTRIBUTIONS.keys())