"""DP-EXACT reference solver using bitset DP."""

from __future__ import annotations
from typing import Dict, Sequence
from algorithm.fuzzy import TriangularFuzzyNumber


def dp_exact(items: Sequence[float], target: TriangularFuzzyNumber,
             max_TR: int = 10_000_000) -> Dict:
    if not all(float(a).is_integer() for a in items):
        raise ValueError("dp_exact requires integer items")
    T_L = int(target.T_L)
    T_R = int(target.T_R)
    if T_R > max_TR:
        return {"mu": None, "sum": None, "feasible": False, "solver": "dp_exact",
                "reason": f"T_R={T_R} > max_TR={max_TR}"}
    reachable = 1
    mask = (1 << (T_R + 1)) - 1
    for a in items:
        a = int(a)
        if a <= 0: continue
        reachable |= (reachable << a)
        reachable &= mask
    best_mu = 0.0
    best_S = -1
    for s in range(T_L, T_R + 1):
        if (reachable >> s) & 1:
            mu = target.mu(s)
            if mu > best_mu:
                best_mu = mu
                best_S = s
    return {"mu": best_mu, "sum": best_S if best_S >= 0 else None,
            "feasible": True, "solver": "dp_exact"}