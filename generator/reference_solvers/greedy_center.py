"""GREEDY-CENTER reference solver."""

from __future__ import annotations
from typing import Dict, Sequence
from algorithm.fuzzy import TriangularFuzzyNumber


def greedy_center(items: Sequence[float], target: TriangularFuzzyNumber) -> Dict:
    n = len(items)
    center = target.T_M / n if n > 0 else 0.0
    order = sorted(range(n), key=lambda i: abs(items[i] - center))
    chrom = [0] * n
    S = 0.0
    for i in order:
        if S + items[i] <= target.T_R:
            chrom[i] = 1
            S += items[i]
    return {"mu": target.mu(S), "sum": S, "chromosome": chrom, "solver": "greedy_center"}