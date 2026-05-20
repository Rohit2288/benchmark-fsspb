"""generator/distributions_v2.py — Adversarial distributions for Benchmark-FSSP-2.

Three new distributions extending the original five (uniform, geometric,
bimodal, heavy_tail, hard_ssp):

  1. `near_equal`              Items are nearly identical (base +/- 1%).
                               Destroys impact-aware mutation signal.

  2. `avis_lai`                Items of the form M + delta_i with large M
                               (~2^32) and tiny deltas. Inspired by the
                               Lagarias-Odlyzko / Avis-Lai hard SSP family.
                               Cardinality is exposed by the sum, but the
                               subset-sum problem is still NP-hard.

  3. `density_doubled_hard_ssp` Like the existing hard_ssp but with denser
                               modular packing (samples n items from a base
                               of length 2n).

These match the interface of generator/distributions.py: each takes
(n, rng) and returns a list of positive integers.
"""

from __future__ import annotations
from typing import List

import numpy as np

# Reuse _next_prime from v1 distributions
from generator.distributions import _next_prime


# ----------------------------------------------------------------------
# 1. near_equal
# ----------------------------------------------------------------------
def generate_near_equal(n: int, rng: np.random.Generator,
                        base: int = 1000, jitter_pct: float = 0.01) -> List[int]:
    """Items in [base*(1-jitter_pct), base*(1+jitter_pct)].

    Adversarial property: every item has near-identical magnitude, so
    rho_i = a_i / delta_min is nearly constant for all i. This removes the
    discriminating signal that impact-aware mutation relies on.

    Subset-sum-wise: a subset of cardinality k has sum approximately k * base,
    so distinguishing T_M from a near-T_M sum often comes down to choosing
    among many nearly-equivalent subsets.
    """
    jitter_range = max(1, int(base * jitter_pct))
    items = base + rng.integers(-jitter_range, jitter_range + 1, size=n)
    return [int(max(1, x)) for x in items]


# ----------------------------------------------------------------------
# 2. avis_lai
# ----------------------------------------------------------------------
def generate_avis_lai(n: int, rng: np.random.Generator,
                      M_base: int = 1 << 32,
                      delta_range: int = 1000) -> List[int]:
    """Items of the form M + delta_i.

    The base magnitude M is large (2^32), so item sums are dominated by
    cardinality: sum_S a_i = |S| * M + sum_S delta_i. With T_M chosen near
    floor(n/2) * M, finding a subset whose sum matches T_M requires
    identifying subsets of EXACTLY the right cardinality AND with the right
    sum of deltas.

    This is hard because:
      - Cardinality must be exact (off by 1 -> sum differs by ~M, way outside support)
      - Within correct-cardinality subsets, the delta-sum must also match
      - There are C(n, n/2) such subsets, exponentially many

    Adversarial property: the dominant-magnitude term confuses greedy and
    impact-based heuristics. The exact-cardinality constraint defeats
    naive bit-flip search.
    """
    if n > 500:
        raise ValueError(f"avis_lai capped at n=500 (numerical stability), got {n}")
    deltas = rng.integers(-delta_range, delta_range + 1, size=n)
    items = [int(M_base + int(deltas[i])) for i in range(n)]
    return items


# ----------------------------------------------------------------------
# 3. density_doubled_hard_ssp
# ----------------------------------------------------------------------
def generate_density_doubled_hard_ssp(n: int,
                                      rng: np.random.Generator) -> List[int]:
    """Denser version of hard_ssp.

    Construction:
      1. Build a superincreasing base sequence of length 2n.
      2. Sample n indices uniformly without replacement.
      3. Apply modular multiplication by random w mod prime p (per hard_ssp).

    Adversarial property: the 'interesting subset' size in classic hard_ssp
    is ~n/3 (one third of items). Here it's biased toward ~n/2, doubling
    the density of relevant items and making it harder to converge to one
    of the few optimal subsets.

    Performance notes:
      - We track the running sum S incrementally (NOT sum(base) each iter)
      - We hard-cap base values at ~10^15 to keep numbers manageable
      - At n=50 the base length is 100, base[-1] grows to ~bump_cap * 100
    """
    if n > 100:
        raise ValueError(f"density_doubled_hard_ssp capped at n=100, got {n}")
    if n < 4:
        raise ValueError(f"density_doubled_hard_ssp requires n >= 4, got {n}")

    BASE_VALUE_CAP = 10 ** 9       # cap on individual base values (keeps _next_prime fast)
    BUMP_CAP = 10_000              # cap on individual bump magnitude

    base_len = 2 * n
    base = [1]
    S = 1                          # running sum of base[]
    for _ in range(base_len - 1):
        bump_upper = min(int(base[-1]), BUMP_CAP)
        if bump_upper < 1: bump_upper = 1
        bump = int(rng.integers(1, bump_upper + 1))
        next_val = S + bump
        # Cap to prevent runaway growth
        if next_val > BASE_VALUE_CAP:
            next_val = BASE_VALUE_CAP + int(rng.integers(1, bump_upper + 1))
        base.append(next_val)
        S += next_val

    # Sample n items from the 2n base
    indices = rng.choice(len(base), size=n, replace=False)
    base_sub = [int(base[int(i)]) for i in indices]

    # Modular multiply to obscure structure (per classic hard_ssp)
    max_b = max(base_sub)
    p_seed = min(2 * max_b, 10**18)
    p = _next_prime(p_seed)
    w_upper = min(p, 10**18)
    w = int(rng.integers(2, w_upper))
    while w % p == 0:
        w = int(rng.integers(2, w_upper))
    items = [int((b * w) % p) for b in base_sub]
    items = [max(1, x) for x in items]
    rng.shuffle(items)
    return items


# ----------------------------------------------------------------------
# Registry
# ----------------------------------------------------------------------
_DISTRIBUTIONS_V2 = {
    "near_equal":               generate_near_equal,
    "avis_lai":                 generate_avis_lai,
    "density_doubled_hard_ssp": generate_density_doubled_hard_ssp,
}

DISTRIBUTION_NAMES_V2 = sorted(_DISTRIBUTIONS_V2.keys())


def generate_items_v2(n: int, distribution: str,
                      rng: np.random.Generator) -> List[int]:
    """Dispatcher for v2 distributions only."""
    if distribution not in _DISTRIBUTIONS_V2:
        raise ValueError(f"Unknown v2 distribution {distribution}. "
                         f"Available: {DISTRIBUTION_NAMES_V2}")
    return _DISTRIBUTIONS_V2[distribution](n, rng)


def generate_items_combined(n: int, distribution: str,
                            rng: np.random.Generator) -> List[int]:
    """Dispatcher that handles BOTH v1 and v2 distributions.
    Use this if you want a single function that covers everything.
    """
    if distribution in _DISTRIBUTIONS_V2:
        return _DISTRIBUTIONS_V2[distribution](n, rng)
    # Fall back to v1
    from generator.distributions import generate_items
    return generate_items(n, distribution, rng)