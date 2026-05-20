"""Witness sampling and fuzzy target construction."""

from __future__ import annotations
from typing import List, Sequence, Tuple
import numpy as np


def sample_witness(items: Sequence[float], rng: np.random.Generator) -> List[int]:
    n = len(items)
    if n < 4:
        raise ValueError(f"n must be >= 4, got {n}")
    p = float(rng.beta(4.0, 4.0))
    k = max(2, min(n - 2, round(n * p)))
    indices = rng.choice(n, size=k, replace=False)
    return sorted(int(i) for i in indices)


def jittered_TM(witness_sum: int, rng: np.random.Generator) -> int:
    jitter_range = max(1, round(0.01 * witness_sum))
    jitter = int(rng.integers(-jitter_range, jitter_range + 1))
    return max(1, witness_sum + jitter)


def fuzzy_bounds(T_M, spread_ratio, asymmetry, total_sum) -> Tuple[int, int]:
    total_spread = spread_ratio * T_M
    delta_R = total_spread / (1.0 + asymmetry)
    delta_L = asymmetry * delta_R
    T_L = max(1, T_M - round(delta_L))
    T_R = min(total_sum, T_M + round(delta_R))
    return int(T_L), int(T_R)