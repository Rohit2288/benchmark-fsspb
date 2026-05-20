"""Master benchmark generator."""

from __future__ import annotations
import argparse
import datetime
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from algorithm.fuzzy import TriangularFuzzyNumber
from generator.calibrate import calibrate
from generator.distributions import generate_items
from generator.validate import validate_instance
from generator.witness import fuzzy_bounds, jittered_TM, sample_witness


GENERATOR_VERSION = "1.0.0"
SCHEMA_VERSION = "1.0"

FULL_AXES = {
    "n": [20, 50, 100, 200, 500, 1000],
    "distribution": ["uniform", "geometric", "bimodal", "heavy_tail", "hard_ssp"],
    "spread_ratio": [0.01, 0.05, 0.10, 0.25],
    "asymmetry": [1.0, 0.5, 2.0],
}
FULL_SEEDS_PER_CONFIG = 10

MINI_AXES = {
    "n": [50, 100],
    "distribution": ["uniform", "geometric", "bimodal", "heavy_tail"],
    "spread_ratio": [0.01, 0.05],
    "asymmetry": [1.0, 2.0],
}
MINI_SEEDS_PER_CONFIG = 2


def _seed_from_params(n, dist, delta, asym, seed):
    key = f"{n}|{dist}|{delta}|{asym}|{seed}".encode("utf-8")
    h = hashlib.sha256(key).digest()
    return int.from_bytes(h[:8], byteorder="big", signed=False)


def _asymmetry_to_id(asym):
    if abs(asym - 1.0) < 1e-9: return "sym"
    if asym > 1.0: return f"l{int(round(asym))}"
    return f"r{int(round(1.0 / asym))}"


def _make_instance_id(n, dist, delta, asym, seed):
    return (f"fsspb-{dist}-n{n}-d{int(round(delta * 100)):02d}"
            f"-{_asymmetry_to_id(asym)}-s{seed:02d}")


def _canonical_dumps(instance):
    payload = {k: v for k, v in instance.items() if k != "checksum_sha256"}
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _add_checksum(instance):
    canonical = _canonical_dumps(instance).encode("utf-8")
    instance["checksum_sha256"] = hashlib.sha256(canonical).hexdigest()


def build_instance(n, dist, delta, asym, seed, max_attempts=50):
    base_seed = _seed_from_params(n, dist, delta, asym, seed)
    for attempt in range(max_attempts):
        # rng = np.random.Generator(np.random.PCG64(base_seed + attempt))
        # items = generate_items(n, dist, rng)
        # widx = sample_witness(items, rng)
        # S_0 = sum(items[i] for i in widx)
        # T_M = jittered_TM(S_0, rng)
        # total = sum(items)
        # T_L, T_R = fuzzy_bounds(T_M, delta, asym, total)
        # tfn = TriangularFuzzyNumber(T_L=T_L, T_M=T_M, T_R=T_R)
        # mu_w = tfn.mu(S_0)
        rng = np.random.Generator(np.random.PCG64(base_seed + attempt))
        items = generate_items(n, dist, rng)
        widx = sample_witness(items, rng)
        S_0 = sum(items[i] for i in widx)
        T_M = jittered_TM(S_0, rng)
        total = sum(items)
        T_L, T_R = fuzzy_bounds(T_M, delta, asym, total)

        # Guard: when the witness is near-full, T_R can be clamped below T_M
        # by `min(total, ...)` in fuzzy_bounds. Treat as a failed attempt
        # (retry with a different witness) rather than crashing.
        if not (T_L <= T_M <= T_R):
            continue
        # Same guard for the witness lying outside the support after clamping.
        if not (T_L <= S_0 <= T_R):
            continue

        tfn = TriangularFuzzyNumber(T_L=T_L, T_M=T_M, T_R=T_R)
        mu_w = tfn.mu(S_0)
        instance = {
            "schema_version": SCHEMA_VERSION,
            "instance_id": _make_instance_id(n, dist, delta, asym, seed),
            "metadata": {
                "n": n, "distribution": dist, "spread_ratio": delta,
                "asymmetry": asym, "seed": seed,
                "generator_version": GENERATOR_VERSION,
                "generated_utc": datetime.datetime.now(datetime.timezone.utc)
                                  .replace(microsecond=0, tzinfo=None).isoformat() + "Z",
            },
            "items": list(items),
            "target": {"T_L": int(T_L), "T_M": int(T_M), "T_R": int(T_R)},
            "witness": {
                "subset_indices": widx, "subset_sum": int(S_0), "mu_value": mu_w,
            },
            "difficulty": {"greedy_mu": 0.0, "vanilla_ga_median_mu": 0.0, "category": "easy"},
            "checksum_sha256": "0" * 64,
        }
        result = validate_instance(instance)
        if result.passed:
            return instance, attempt + 1
    raise RuntimeError(
        f"Failed for (n={n}, dist={dist}, delta={delta}, asym={asym}, seed={seed}) "
        f"after {max_attempts} attempts.")


def write_instance(instance, out_dir):
    tfn = TriangularFuzzyNumber.from_dict(instance["target"])
    scores = calibrate(instance["items"], tfn)
    instance["difficulty"] = scores
    _add_checksum(instance)
    dist = instance["metadata"]["distribution"]
    n = instance["metadata"]["n"]
    sub = out_dir / dist / f"n{n}"
    sub.mkdir(parents=True, exist_ok=True)
    path = sub / f"{instance['instance_id']}.json"
    with open(path, "w") as f:
        json.dump(instance, f, indent=2, sort_keys=True)
    return path


def generate_suite(axes, seeds_per_config, out_root, verbose=True):
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "instances").mkdir(exist_ok=True)
    records = []
    total = (len(axes["n"]) * len(axes["distribution"]) *
             len(axes["spread_ratio"]) * len(axes["asymmetry"]) * seeds_per_config)
    done = 0
    t0 = time.time()
    for n in axes["n"]:
        for dist in axes["distribution"]:
            if dist == "hard_ssp" and n > 200:
                if verbose: print(f"  skip {dist} for n={n}")
                total -= len(axes["spread_ratio"]) * len(axes["asymmetry"]) * seeds_per_config
                continue
            for delta in axes["spread_ratio"]:
                for asym in axes["asymmetry"]:
                    for seed in range(seeds_per_config):
                        try:
                            inst, attempts = build_instance(n, dist, delta, asym, seed)
                            path = write_instance(inst, out_root / "instances")
                        except RuntimeError as e:
                            if verbose: print(f"  SKIP: {e}")
                            continue
                        rel_path = path.relative_to(out_root)
                        records.append({
                            "id": inst["instance_id"], "path": str(rel_path),
                            "difficulty_category": inst["difficulty"]["category"],
                        })
                        done += 1
                        if verbose and done % 5 == 0:
                            elapsed = time.time() - t0
                            rate = done / elapsed if elapsed > 0 else 0
                            eta = (total - done) / rate if rate > 0 else 0
                            print(f"  [{done}/{total}] {inst['instance_id']} "
                                  f"({inst['difficulty']['category']}) "
                                  f"rate={rate:.2f}/s ETA={eta:.0f}s")
    manifest = {
        "schema_version": SCHEMA_VERSION, "generator_version": GENERATOR_VERSION,
        "total_instances": len(records),
        "axes": {k: list(v) for k, v in axes.items()},
        "seeds_per_config": seeds_per_config,
        "instances": records,
    }
    with open(out_root / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    if verbose:
        print(f"\nWrote {len(records)} instances")
        cat_counts = Counter(r["difficulty_category"] for r in records)
        print("Difficulty:")
        for c in ("easy", "medium", "hard", "very_hard"):
            print(f"  {c:<12}: {cat_counts.get(c, 0)}")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser()
    grp = parser.add_mutually_exclusive_group()
    grp.add_argument("--mini", action="store_true")
    grp.add_argument("--full", action="store_true")
    parser.add_argument("--out", default="instances_out")
    args = parser.parse_args(argv)
    if args.full:
        axes, seeds = FULL_AXES, FULL_SEEDS_PER_CONFIG
    else:
        axes, seeds = MINI_AXES, MINI_SEEDS_PER_CONFIG
    out_root = _REPO_ROOT / args.out
    generate_suite(axes, seeds, out_root)
    return 0


if __name__ == "__main__":
    sys.exit(main())