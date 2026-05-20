"""RANDOM-SEARCH reference solver."""

from __future__ import annotations
import random
from typing import Dict, Optional, Sequence
from algorithm.fuzzy import TriangularFuzzyNumber


def random_search(items: Sequence[float], target: TriangularFuzzyNumber,
                  budget: int = 10_000, seed: Optional[int] = None) -> Dict:
    n = len(items)
    rng = random.Random(seed)
    best_mu = 0.0
    best_chrom = [0] * n
    best_sum = 0.0
    density = min(1.0, target.T_M / max(sum(items), 1e-9))
    for _ in range(budget):
        chrom = [1 if rng.random() < density else 0 for _ in range(n)]
        s = sum(a for a, b in zip(items, chrom) if b == 1)
        mu = target.mu(s)
        if mu > best_mu:
            best_mu = mu
            best_chrom = chrom
            best_sum = s
    return {"mu": best_mu, "sum": best_sum, "chromosome": best_chrom,
            "fitness_evals": budget, "solver": "random_search"}