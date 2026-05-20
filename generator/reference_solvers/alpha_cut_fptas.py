"""ALPHA-CUT-FPTAS reference solver."""

from __future__ import annotations
import math
from typing import Dict, Optional, Sequence
from algorithm.fuzzy import TriangularFuzzyNumber


def _iss_feasible(items, L, R, eps=0.01):
    if not items: return None
    n = len(items)
    if R <= 0: return None
    K = max(1.0, eps * R / max(n, 1))
    scaled_items = [max(1, int(math.floor(a / K))) for a in items]
    scaled_R = int(math.floor(R / K))
    scaled_L = int(math.ceil(L / K))
    if scaled_R <= 0: return None
    reachable = 1
    mask = (1 << (scaled_R + 1)) - 1
    for a in scaled_items:
        reachable |= (reachable << a)
        reachable &= mask
    s = scaled_R
    while s >= max(0, scaled_L):
        if (reachable >> s) & 1:
            return s * K
        s -= 1
    return None


def alpha_cut_fptas(items: Sequence[float], target: TriangularFuzzyNumber,
                    eps: float = 0.01) -> Dict:
    L1, R1 = target.alpha_cut(1.0)
    found_S = _iss_feasible(items, L1, R1, eps)
    if found_S is not None and target.mu(found_S) >= 1.0 - eps:
        return {"mu": target.mu(found_S), "alpha": 1.0, "sum": found_S,
                "solver": "alpha_cut_fptas", "eps": eps}
    lo, hi = 0.0, 1.0
    best_alpha = 0.0
    best_sum: Optional[float] = None
    n_iters = max(1, int(math.ceil(math.log2(1.0 / eps))))
    for _ in range(n_iters):
        mid = 0.5 * (lo + hi)
        L_mid, R_mid = target.alpha_cut(mid)
        s = _iss_feasible(items, L_mid, R_mid, eps)
        if s is not None:
            best_alpha = mid
            best_sum = s
            lo = mid
        else:
            hi = mid
    if best_sum is None:
        L0, R0 = target.alpha_cut(eps)
        s = _iss_feasible(items, L0, R0, eps)
        best_alpha = eps
        best_sum = s if s is not None else 0.0
    return {"mu": target.mu(best_sum), "alpha": best_alpha, "sum": best_sum,
            "solver": "alpha_cut_fptas", "eps": eps}