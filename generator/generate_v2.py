"""generator/generate_v2.py — Benchmark-FSSP-2 generator.

THREE sub-suites:

  Sub-suite T (Tight-spread):
    Existing v1 distributions (uniform, geometric, bimodal, heavy_tail,
    hard_ssp), but at much tighter spreads (delta = 0.0001, 0.0005) at
    n = 500 and 1000. Tests whether algorithms can find subsets within
    a very narrow window around T_M.

  Sub-suite A (Adversarial-distribution):
    New v2 distributions (near_equal, avis_lai, density_doubled_hard_ssp)
    at standard spreads.

  Sub-suite U (Unreachable-T_M):
    Existing v1 distributions, but T_M is chosen DELIBERATELY such that no
    subset sum equals T_M exactly. mu* < 1 by construction. Only generated
    at n <= 22 where exhaustive enumeration is tractable.

All instances share the v1 JSON schema with one addition: a new
`construction` block in `metadata` recording which sub-suite produced
the instance:

    "construction": {
        "v2_suite": "T" | "A" | "U",
        "v2_description": "tight_spread" | "adversarial_distribution" | "unreachable_TM",
        "v2_axes": {...sub-suite-specific extra fields...}
    }

Instance IDs use prefix `fsspb2-`:
    fsspb2-T-<dist>-n<N>-d<spread*10000:04d>-<asym>-s<seed>
    fsspb2-A-<dist>-n<N>-d<spread*100:02d>-<asym>-s<seed>
    fsspb2-U-<dist>-n<N>-gap<gap>-<asym>-s<seed>
"""
from __future__ import annotations
import argparse
import datetime
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from algorithm.fuzzy import TriangularFuzzyNumber
from generator.distributions import generate_items
from generator.distributions_v2 import generate_items_v2, DISTRIBUTION_NAMES_V2
from generator.witness import fuzzy_bounds, jittered_TM, sample_witness


GENERATOR_VERSION = "2.0.0"
SCHEMA_VERSION = "1.1"  # bumped: added `construction` field


# ----------------------------------------------------------------------
# Sub-suite axes
# ----------------------------------------------------------------------
SUITE_T_AXES = {
    "n":            [500, 1000],
    "distribution": ["uniform", "geometric", "bimodal", "heavy_tail"],
    "spread_ratio": [0.0001, 0.0005],
    "asymmetry":    [1.0, 0.5, 2.0],
}
SUITE_T_SEEDS = 5      # ~120 instances at full axes (4 dist * 2 n * 2 spr * 3 asym * 5 seeds)

SUITE_A_AXES = {
    "n":            [50, 100, 200, 500],
    "distribution": ["near_equal", "avis_lai", "density_doubled_hard_ssp"],
    "spread_ratio": [0.01, 0.05, 0.10],
    "asymmetry":    [1.0, 0.5, 2.0],
}
SUITE_A_SEEDS = 4      # ~432 instances at full axes (4 n * 3 dist * 3 spr * 3 asym * 4 seeds)
                       # but: density_doubled_hard_ssp capped at n=100, avis_lai at n=500
                       # actual count will be lower after capping

SUITE_U_AXES = {
    "n":            [15, 18, 20, 22],
    # NOTE: hard_ssp is excluded because its huge item magnitudes
    # (~10^7 at n=15) make bitset-based subset-sum enumeration intractable.
    # Suite U relies on enumerating all 2^n subset sums to find an
    # unreachable T_M, which requires a bitset of width sum(items).
    "distribution": ["uniform", "geometric", "heavy_tail", "bimodal"],
    "spread_ratio": [0.01, 0.05],
    "asymmetry":    [1.0, 0.5, 2.0],
}
SUITE_U_SEEDS = 4      # ~192 instances at full axes


# ----------------------------------------------------------------------
# Shared helpers (mirror v1's generate.py)
# ----------------------------------------------------------------------
def _seed_from_params(suite: str, n: int, dist: str, delta: float, asym: float,
                      seed: int, extra: str = "") -> int:
    key = f"v2|{suite}|{n}|{dist}|{delta}|{asym}|{seed}|{extra}".encode("utf-8")
    h = hashlib.sha256(key).digest()
    return int.from_bytes(h[:8], byteorder="big", signed=False)


def _asymmetry_to_id(asym: float) -> str:
    if abs(asym - 1.0) < 1e-9: return "sym"
    if asym > 1.0: return f"l{int(round(asym))}"
    return f"r{int(round(1.0 / asym))}"


def _canonical_dumps(instance: Dict[str, Any]) -> str:
    payload = {k: v for k, v in instance.items() if k != "checksum_sha256"}
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _add_checksum(instance: Dict[str, Any]) -> None:
    canonical = _canonical_dumps(instance).encode("utf-8")
    instance["checksum_sha256"] = hashlib.sha256(canonical).hexdigest()


def _make_id(suite_tag: str, dist: str, n: int, delta: float,
             asym: float, seed: int, extra: Optional[str] = None) -> str:
    """Suite tag: T, A, or U. delta encoded with adaptive precision."""
    # Encode delta tightly: for very small deltas, use 4 digits
    if delta < 0.01:
        d_str = f"d{int(round(delta * 10000)):04d}"
    else:
        d_str = f"d{int(round(delta * 100)):02d}"
    base = (f"fsspb2-{suite_tag}-{dist}-n{n}-{d_str}"
            f"-{_asymmetry_to_id(asym)}-s{seed:02d}")
    if extra:
        base += f"-{extra}"
    return base


# ----------------------------------------------------------------------
# Sub-suite T: tight-spread on existing distributions
# ----------------------------------------------------------------------
def build_suite_T_instance(n: int, dist: str, delta: float, asym: float,
                           seed: int, max_attempts: int = 50) -> Tuple[Dict, int]:
    base_seed = _seed_from_params("T", n, dist, delta, asym, seed)
    for attempt in range(max_attempts):
        rng = np.random.Generator(np.random.PCG64(base_seed + attempt))
        items = generate_items(n, dist, rng)
        widx = sample_witness(items, rng)
        S_0 = sum(items[i] for i in widx)
        T_M = jittered_TM(S_0, rng)
        total = sum(items)
        T_L, T_R = fuzzy_bounds(T_M, delta, asym, total)
        if not (T_L <= T_M <= T_R): continue
        if not (T_L <= S_0 <= T_R): continue
        tfn = TriangularFuzzyNumber(T_L=T_L, T_M=T_M, T_R=T_R)
        mu_w = tfn.mu(S_0)
        return _make_instance_dict(
            suite="T", suite_desc="tight_spread",
            n=n, dist=dist, delta=delta, asym=asym, seed=seed,
            items=items, widx=widx, S_0=S_0,
            T_L=T_L, T_M=T_M, T_R=T_R, mu_w=mu_w,
            extra_axes={"target_spread_ratio": delta},
        ), attempt + 1
    raise RuntimeError(f"suite_T: failed after {max_attempts} attempts "
                       f"(n={n}, dist={dist}, delta={delta}, asym={asym}, seed={seed})")


# ----------------------------------------------------------------------
# Sub-suite A: adversarial distributions
# ----------------------------------------------------------------------
def build_suite_A_instance(n: int, dist: str, delta: float, asym: float,
                           seed: int, max_attempts: int = 50) -> Tuple[Dict, int]:
    base_seed = _seed_from_params("A", n, dist, delta, asym, seed)
    for attempt in range(max_attempts):
        rng = np.random.Generator(np.random.PCG64(base_seed + attempt))
        items = generate_items_v2(n, dist, rng)
        widx = sample_witness(items, rng)
        S_0 = sum(items[i] for i in widx)
        T_M = jittered_TM(S_0, rng)
        total = sum(items)
        T_L, T_R = fuzzy_bounds(T_M, delta, asym, total)
        if not (T_L <= T_M <= T_R): continue
        if not (T_L <= S_0 <= T_R): continue
        tfn = TriangularFuzzyNumber(T_L=T_L, T_M=T_M, T_R=T_R)
        mu_w = tfn.mu(S_0)
        return _make_instance_dict(
            suite="A", suite_desc="adversarial_distribution",
            n=n, dist=dist, delta=delta, asym=asym, seed=seed,
            items=items, widx=widx, S_0=S_0,
            T_L=T_L, T_M=T_M, T_R=T_R, mu_w=mu_w,
            extra_axes={"v2_distribution": dist},
        ), attempt + 1
    raise RuntimeError(f"suite_A: failed after {max_attempts} attempts "
                       f"(n={n}, dist={dist}, delta={delta}, asym={asym}, seed={seed})")


# ----------------------------------------------------------------------
# Sub-suite U: unreachable T_M
# ----------------------------------------------------------------------
def _all_subset_sums(items: List[int], n_max: int = 22) -> set:
    """Return the set of every achievable subset sum.

    Uses bitset arithmetic — O(n * max_sum) time, but max_sum can be huge
    for hard_ssp. We cap items count at n_max for safety.

    Performance note: for hard_ssp where items can be ~10^7 each and total
    can be ~10^8, naive bit extraction (shift-by-1 loop) is O(total) integer
    shifts which is too slow. We use a smarter extraction based on lowest
    set bit (LSB) isolation: `lsb = bits & -bits; pos = lsb.bit_length() - 1`.
    Each LSB extraction is O(1) amortised; total extractions = |reachable|.
    """
    n = len(items)
    if n > n_max:
        raise ValueError(f"_all_subset_sums capped at n={n_max}, got n={n}")
    # bitset[i] is 1 if sum i is achievable
    bits = 1  # bit 0 set: empty subset sum 0
    for a in items:
        bits |= bits << a

    # Extract positions of all set bits efficiently using LSB isolation.
    # This is O(|reachable|), not O(max_sum).
    sums = set()
    while bits:
        lsb = bits & -bits          # isolate lowest set bit
        pos = lsb.bit_length() - 1  # position of that bit
        sums.add(pos)
        bits ^= lsb                 # clear that bit
    return sums


def _pick_unreachable_TM(items: List[int], rng: np.random.Generator,
                         reachable: set,
                         total: int,
                         target_gap_min: int = 1,
                         target_gap_max: int = 100) -> Tuple[int, int]:
    """Pick T_M such that T_M is NOT a reachable subset sum, but the nearest
    reachable sum is within [target_gap_min, target_gap_max] of T_M.

    Returns (T_M, nearest_reachable_sum_distance).

    Strategy: subset sums in [0, total] are typically very dense near total/2
    (most integers there ARE reachable). We search in a broader band and
    also look in the "thinner" regions toward the edges.
    """
    if not reachable:
        raise ValueError("reachable is empty (unexpected)")

    # Search in the entire [items_min, total - items_min] range
    items_min = min(items) if items else 1
    lo = items_min
    hi = total - items_min
    if lo >= hi:
        raise RuntimeError(f"_pick_unreachable_TM: invalid range [{lo}, {hi}]")

    # Build the sorted reachable list once for efficient "nearest" lookup
    reachable_sorted = sorted(reachable)

    # Sample candidate T_M values from across the range
    candidates = []
    # Generate up to 5000 random candidates
    n_attempts = min(5000, (hi - lo))
    sampled = rng.integers(lo, hi + 1, size=n_attempts)
    sampled_unique = list(set(int(s) for s in sampled))
    rng.shuffle(sampled_unique)

    import bisect
    for cand in sampled_unique:
        if cand in reachable:
            continue
        # Find the nearest reachable value via binary search
        idx = bisect.bisect_left(reachable_sorted, cand)
        # Check both sides
        candidates_dist = []
        if idx > 0:
            candidates_dist.append(cand - reachable_sorted[idx - 1])
        if idx < len(reachable_sorted):
            candidates_dist.append(reachable_sorted[idx] - cand)
        if not candidates_dist:
            continue
        min_gap = min(candidates_dist)
        if target_gap_min <= min_gap <= target_gap_max:
            candidates.append((cand, min_gap))
        if len(candidates) >= 50:
            break

    if not candidates:
        # Last resort: relax the gap constraint somewhat and try again
        for cand in sampled_unique[:500]:
            if cand in reachable:
                continue
            idx = bisect.bisect_left(reachable_sorted, cand)
            candidates_dist = []
            if idx > 0:
                candidates_dist.append(cand - reachable_sorted[idx - 1])
            if idx < len(reachable_sorted):
                candidates_dist.append(reachable_sorted[idx] - cand)
            if candidates_dist:
                candidates.append((cand, min(candidates_dist)))

    if not candidates:
        raise RuntimeError(
            f"_pick_unreachable_TM: no T_M outside reachable found. "
            f"|reachable|={len(reachable)}, range=[{lo}, {hi}].")

    # Pick one uniformly
    idx = int(rng.integers(0, len(candidates)))
    return candidates[idx]


def build_suite_U_instance(n: int, dist: str, delta: float, asym: float,
                           seed: int, max_attempts: int = 50) -> Tuple[Dict, int]:
    if n > 22:
        raise ValueError(f"suite_U requires n <= 22 (exhaustive enumeration), got {n}")
    base_seed = _seed_from_params("U", n, dist, delta, asym, seed)
    for attempt in range(max_attempts):
        rng = np.random.Generator(np.random.PCG64(base_seed + attempt))
        items = generate_items(n, dist, rng)
        total = sum(items)
        try:
            reachable = _all_subset_sums(items, n_max=22)
        except ValueError:
            continue
        try:
            T_M, gap = _pick_unreachable_TM(
                items, rng, reachable, total,
                target_gap_min=1, target_gap_max=100,
            )
        except RuntimeError:
            continue
        T_L, T_R = fuzzy_bounds(T_M, delta, asym, total)
        if not (T_L <= T_M <= T_R): continue
        # Note: NO witness with mu = 1 exists for these instances.
        # We pick the witness as the closest reachable subset.
        closest_reachable = min(reachable, key=lambda s: abs(s - T_M))
        # Find one subset that achieves this sum (any will do for the witness)
        widx = _find_subset_with_sum(items, closest_reachable, n_max=22)
        S_0 = sum(items[i] for i in widx)
        assert S_0 == closest_reachable
        if not (T_L <= S_0 <= T_R):
            # Reachable sum may fall outside support if spread is very tight.
            # Try next attempt.
            continue
        tfn = TriangularFuzzyNumber(T_L=T_L, T_M=T_M, T_R=T_R)
        mu_w = tfn.mu(S_0)
        # mu_w < 1 by construction (since closest_reachable != T_M)
        # Compute the actual true optimum: highest mu over all reachable sums
        true_mu_star = max(tfn.mu(s) for s in reachable if T_L <= s <= T_R)
        return _make_instance_dict(
            suite="U", suite_desc="unreachable_TM",
            n=n, dist=dist, delta=delta, asym=asym, seed=seed,
            items=items, widx=widx, S_0=S_0,
            T_L=T_L, T_M=T_M, T_R=T_R, mu_w=mu_w,
            extra_axes={
                "TM_unreachable": True,
                "nearest_reachable_gap": int(gap),
                "true_optimum_mu": float(true_mu_star),
                "n_subsets_at_optimum": sum(
                    1 for s in reachable if T_L <= s <= T_R and tfn.mu(s) == true_mu_star
                ),
            },
        ), attempt + 1
    raise RuntimeError(f"suite_U: failed after {max_attempts} attempts "
                       f"(n={n}, dist={dist}, delta={delta}, asym={asym}, seed={seed})")


def _find_subset_with_sum(items: List[int], target_sum: int,
                          n_max: int = 22) -> List[int]:
    """Find one subset of items whose sum equals target_sum.

    Uses dynamic programming with reconstruction:
      - dp[j] = (i, prev_j) means sum j was first reached by adding item i to sum prev_j
      - Forward pass: O(n * target_sum) time
      - Backtrack: O(n) time
    Much faster than brute-force 2^n enumeration when target_sum is bounded.
    """
    n = len(items)
    if n > n_max:
        raise ValueError(f"_find_subset_with_sum capped at n={n_max}, got n={n}")
    if target_sum < 0:
        raise ValueError(f"target_sum must be non-negative, got {target_sum}")
    if target_sum == 0:
        return []

    # dp[j] = index of item that first contributed to reaching sum j, or -1 if unreachable
    # parent[j] = previous sum before adding dp[j]
    dp = [-1] * (target_sum + 1)
    parent = [-1] * (target_sum + 1)
    # sum 0 is always reachable with empty subset
    reachable = {0}

    for i, a in enumerate(items):
        if a > target_sum:
            continue
        # Iterate in DECREASING order so we don't use the same item twice
        new_reach = []
        for j in sorted(reachable, reverse=True):
            nj = j + a
            if nj > target_sum: continue
            if nj in reachable: continue
            dp[nj] = i
            parent[nj] = j
            new_reach.append(nj)
        reachable.update(new_reach)
        if target_sum in reachable:
            break

    if target_sum not in reachable:
        raise ValueError(f"No subset sums to {target_sum}")

    # Backtrack
    subset = []
    cur = target_sum
    while cur > 0:
        i = dp[cur]
        if i < 0:
            raise RuntimeError(f"Backtrack failed at sum {cur}")
        subset.append(i)
        cur = parent[cur]
    return sorted(subset)


# ----------------------------------------------------------------------
# Shared instance-dict builder
# ----------------------------------------------------------------------
def _make_instance_dict(suite: str, suite_desc: str,
                        n: int, dist: str, delta: float, asym: float,
                        seed: int, items: List[int], widx: List[int],
                        S_0: int, T_L: int, T_M: int, T_R: int, mu_w: float,
                        extra_axes: Dict[str, Any]) -> Dict[str, Any]:
    inst_id = _make_id(suite, dist, n, delta, asym, seed)
    return {
        "schema_version": SCHEMA_VERSION,
        "instance_id": inst_id,
        "metadata": {
            "n": n, "distribution": dist, "spread_ratio": delta,
            "asymmetry": asym, "seed": seed,
            "generator_version": GENERATOR_VERSION,
            "generated_utc": datetime.datetime.now(datetime.timezone.utc)
                             .replace(microsecond=0, tzinfo=None).isoformat() + "Z",
            "construction": {
                "v2_suite": suite,
                "v2_description": suite_desc,
                "v2_axes": extra_axes,
            },
        },
        "items": [int(x) for x in items],
        "target": {"T_L": int(T_L), "T_M": int(T_M), "T_R": int(T_R)},
        "witness": {
            "subset_indices": [int(i) for i in widx],
            "subset_sum": int(S_0),
            "mu_value": float(mu_w),
        },
        "difficulty": {
            "greedy_mu": 0.0, "vanilla_ga_median_mu": 0.0, "category": "tbd",
        },
        "checksum_sha256": "0" * 64,
    }


# ----------------------------------------------------------------------
# Validator (relaxed for suite U)
# ----------------------------------------------------------------------
def validate_v2(instance: Dict[str, Any]) -> List[str]:
    """Return list of issues. Empty list = OK."""
    errors = []
    n = instance["metadata"]["n"]
    items = instance["items"]
    if len(items) != n:
        errors.append(f"len(items)={len(items)} != n={n}")
    if any(a <= 0 for a in items):
        errors.append("items contains non-positive values")
    t = instance["target"]
    if not (t["T_L"] <= t["T_M"] <= t["T_R"]):
        errors.append(f"Target not ordered: {t}")
    w = instance["witness"]
    S_0 = sum(items[i] for i in w["subset_indices"])
    if S_0 != w["subset_sum"]:
        errors.append(f"Witness sum mismatch: {S_0} != {w['subset_sum']}")
    # In suite U, witness mu can be < 1 (T_M is unreachable). That's OK.
    return errors


# ----------------------------------------------------------------------
# Write instance to disk
# ----------------------------------------------------------------------
def write_instance(instance: Dict[str, Any], out_dir: Path) -> Path:
    _add_checksum(instance)
    dist = instance["metadata"]["distribution"]
    n = instance["metadata"]["n"]
    suite = instance["metadata"]["construction"]["v2_suite"]
    sub = out_dir / f"suite_{suite}" / dist / f"n{n}"
    sub.mkdir(parents=True, exist_ok=True)
    path = sub / f"{instance['instance_id']}.json"
    with open(path, "w") as f:
        json.dump(instance, f, indent=2, sort_keys=True)
    return path


# ----------------------------------------------------------------------
# Sub-suite drivers
# ----------------------------------------------------------------------
def generate_suite_T(out_root: Path, verbose: bool = True) -> List[Dict]:
    records = []
    total = (len(SUITE_T_AXES["n"]) * len(SUITE_T_AXES["distribution"]) *
             len(SUITE_T_AXES["spread_ratio"]) * len(SUITE_T_AXES["asymmetry"]) *
             SUITE_T_SEEDS)
    done = 0
    t0 = time.time()
    if verbose: print(f"\n=== Sub-suite T (Tight-spread) — target {total} instances ===")
    for n in SUITE_T_AXES["n"]:
        for dist in SUITE_T_AXES["distribution"]:
            if dist == "hard_ssp" and n > 200:
                continue
            for delta in SUITE_T_AXES["spread_ratio"]:
                for asym in SUITE_T_AXES["asymmetry"]:
                    for seed in range(SUITE_T_SEEDS):
                        try:
                            inst, _ = build_suite_T_instance(n, dist, delta, asym, seed)
                        except RuntimeError as e:
                            if verbose: print(f"  SKIP T: {e}")
                            continue
                        path = write_instance(inst, out_root / "instances")
                        records.append({"id": inst["instance_id"],
                                        "path": str(path.relative_to(out_root)),
                                        "suite": "T"})
                        done += 1
                        if verbose and done % 5 == 0:
                            el = time.time() - t0
                            print(f"  T [{done}/{total}] {inst['instance_id']}  "
                                  f"rate={done/max(el,1e-9):.1f}/s")
    if verbose: print(f"=== Sub-suite T done: {len(records)} instances ===")
    return records


def generate_suite_A(out_root: Path, verbose: bool = True) -> List[Dict]:
    records = []
    done = 0
    t0 = time.time()
    if verbose: print(f"\n=== Sub-suite A (Adversarial-distribution) ===")
    for n in SUITE_A_AXES["n"]:
        for dist in SUITE_A_AXES["distribution"]:
            # Caps per distribution
            if dist == "density_doubled_hard_ssp" and n > 100: continue
            if dist == "avis_lai" and n > 500: continue
            for delta in SUITE_A_AXES["spread_ratio"]:
                for asym in SUITE_A_AXES["asymmetry"]:
                    for seed in range(SUITE_A_SEEDS):
                        try:
                            inst, _ = build_suite_A_instance(n, dist, delta, asym, seed)
                        except RuntimeError as e:
                            if verbose: print(f"  SKIP A: {e}")
                            continue
                        path = write_instance(inst, out_root / "instances")
                        records.append({"id": inst["instance_id"],
                                        "path": str(path.relative_to(out_root)),
                                        "suite": "A"})
                        done += 1
                        if verbose and done % 5 == 0:
                            el = time.time() - t0
                            print(f"  A [{done}] {inst['instance_id']}  "
                                  f"rate={done/max(el,1e-9):.1f}/s")
    if verbose: print(f"=== Sub-suite A done: {len(records)} instances ===")
    return records


def generate_suite_U(out_root: Path, verbose: bool = True) -> List[Dict]:
    records = []
    done = 0
    t0 = time.time()
    if verbose: print(f"\n=== Sub-suite U (Unreachable-T_M) ===")
    for n in SUITE_U_AXES["n"]:
        for dist in SUITE_U_AXES["distribution"]:
            for delta in SUITE_U_AXES["spread_ratio"]:
                for asym in SUITE_U_AXES["asymmetry"]:
                    for seed in range(SUITE_U_SEEDS):
                        try:
                            inst, _ = build_suite_U_instance(n, dist, delta, asym, seed)
                        except (RuntimeError, ValueError) as e:
                            if verbose: print(f"  SKIP U: {e}")
                            continue
                        path = write_instance(inst, out_root / "instances")
                        records.append({"id": inst["instance_id"],
                                        "path": str(path.relative_to(out_root)),
                                        "suite": "U"})
                        done += 1
                        if verbose and done % 5 == 0:
                            el = time.time() - t0
                            print(f"  U [{done}] {inst['instance_id']}  "
                                  f"rate={done/max(el,1e-9):.1f}/s")
    if verbose: print(f"=== Sub-suite U done: {len(records)} instances ===")
    return records


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="instances_out_v2",
                        help="Output root (default: instances_out_v2)")
    parser.add_argument("--suite", default="all",
                        choices=["all", "T", "A", "U"],
                        help="Generate only one sub-suite (default: all)")
    args = parser.parse_args(argv)

    out_root = _REPO_ROOT / args.out
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "instances").mkdir(exist_ok=True)
    print(f"Output root: {out_root}")

    all_records = []
    if args.suite in ("all", "T"):
        all_records.extend(generate_suite_T(out_root))
    if args.suite in ("all", "A"):
        all_records.extend(generate_suite_A(out_root))
    if args.suite in ("all", "U"):
        all_records.extend(generate_suite_U(out_root))

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "generator_version": GENERATOR_VERSION,
        "total_instances": len(all_records),
        "suites_generated": list({r["suite"] for r in all_records}),
        "instances": all_records,
    }
    with open(out_root / "manifest_v2.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nTotal: {len(all_records)} new instances")
    by_suite = Counter(r["suite"] for r in all_records)
    for suite in sorted(by_suite):
        print(f"  Suite {suite}: {by_suite[suite]} instances")
    return 0


if __name__ == "__main__":
    sys.exit(main())