"""run_v1_ablation_focused.py — Focused WBF-Repair ablation on the 42 hardest v1 instances.

Motivation:
  The v2 ablation on 30 hardest non-trivial Suite U instances showed
  Δ(full - no_repair) = +0.0000 — WBF-Repair contributes nothing measurable.
  The broad v1 ablation (`ablation.csv`, 861 rows) showed the same on aggregate.
  But neither test specifically targeted the 33 'hard' + 9 'very_hard' v1
  instances where the algorithm has actual work to do at all.

  This script settles the question: does WBF-Repair earn its compute on the
  v1 corpus's hardest instances? If yes, we keep it (Option 1, with a tight
  framing). If no, we remove it (Option 2, full clean rewrite).

This script:
  1. Reads results/experiment1.csv to find all instances labelled 'hard' or
     'very_hard'.
  2. Locates the corresponding JSON instance files on disk.
  3. Runs FH-GA in two variants: 'full' (production) and 'no_repair' (WBF
     calls become no-ops), at 5 seeds each.
  4. Records mean/min/max μ* across seeds plus wallclock and FE counts.
  5. Writes results/v1_ablation_focused.csv.

The script handles both v1 and v2 JSON schemas defensively:
  - v1 may use either flat keys (T_L, T_M, T_R, items) or nested
    (target.T_L, etc.); we try both.
  - 'category' label comes from the CSV, not the JSON file.

Usage (from project root):
    python run_v1_ablation_focused.py [--n-seeds 5] [--dry-run]
"""
from __future__ import annotations
import argparse
import csv
import json
import multiprocessing as mp
import statistics
import sys
import time
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from algorithm.fhga import FuzzyHybridGA, FHGAConfig
from algorithm.fuzzy import TriangularFuzzyNumber


REPO_ROOT = Path(__file__).resolve().parent
CSV_PATH = REPO_ROOT / "results" / "experiment1.csv"
OUT_FILE = REPO_ROOT / "results" / "v1_ablation_focused.csv"
N_WORKERS = 7

# Search roots for v1 instance JSONs. We try both common layouts.
# The script will scan whichever exists.
V1_INSTANCE_ROOTS = [
    REPO_ROOT / "instances_out" / "instances",
    REPO_ROOT / "instances_out",
    REPO_ROOT / "instances",
    REPO_ROOT / "benchmark_fssp" / "instances",
    REPO_ROOT / "benchmark-fssp" / "instances",
]


# ----------------------------------------------------------------------
# Variant: FHGA with WBF-Repair body replaced by a no-op
# ----------------------------------------------------------------------
class _NoRepairFHGA(FuzzyHybridGA):
    def _wbf_repair(self, ind):
        return


def fhga_config_for_n(n: int, seed: int) -> FHGAConfig:
    return FHGAConfig(
        pop_size=max(50, 4 * n),
        max_generations=200,
        elite=2,
        tournament_size=3,
        p_c0=0.8,
        p_m0=1.0 / n,
        gamma=0.5,
        p_ls=0.3,
        p_kick=0.1,
        ls_max_iters=20,
        w_max=12,
        eps_stop=1e-3,
        G_stag=20,
        seed=seed,
    )


# ----------------------------------------------------------------------
# Schema-flexible instance reader
# ----------------------------------------------------------------------
def _get_nested(d: dict, *paths: list[str]) -> Optional[float]:
    """Try a sequence of dotted paths; return the first non-None hit."""
    for path in paths:
        cur = d
        for key in path:
            if not isinstance(cur, dict):
                cur = None
                break
            cur = cur.get(key)
            if cur is None:
                break
        if cur is not None:
            return cur
    return None


def read_instance(path: Path) -> dict:
    """Read a v1 or v2 instance JSON, returning a normalised dict.

    Returned keys (guaranteed): items, T_L, T_M, T_R, instance_id.
    Raises KeyError if any required field is missing.
    """
    with open(path) as f:
        data = json.load(f)
    items = data.get("items")
    if items is None:
        raise KeyError(f"{path.name}: missing 'items'")
    # Try flat keys first, then nested under 'target'
    T_L = _get_nested(data, ["T_L"], ["target", "T_L"])
    T_M = _get_nested(data, ["T_M"], ["target", "T_M"])
    T_R = _get_nested(data, ["T_R"], ["target", "T_R"])
    if T_L is None or T_M is None or T_R is None:
        raise KeyError(f"{path.name}: missing T_L/T_M/T_R "
                       f"(tried flat and nested.target)")
    iid = data.get("instance_id") or path.stem
    return {
        "items": items,
        "T_L": float(T_L),
        "T_M": float(T_M),
        "T_R": float(T_R),
        "instance_id": iid,
    }


# ----------------------------------------------------------------------
# Locate v1 instances and match them to CSV-reported categories
# ----------------------------------------------------------------------
def find_hard_v1_instances() -> list[tuple[str, str, Path]]:
    """Return [(instance_id, category, path)] for v1 hard + very_hard instances.

    Reads category labels from experiment1.csv and finds matching JSON files
    on disk. Skips instances whose JSON cannot be found.
    """
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"v1 CSV not found: {CSV_PATH}")

    # First pass: collect instance_id -> category from CSV
    id_to_cat: dict[str, str] = {}
    cats_seen = set()
    with open(CSV_PATH) as f:
        for r in csv.DictReader(f):
            cat = r.get("category", "").strip().lower()
            cats_seen.add(cat)
            if cat in ("hard", "very_hard"):
                id_to_cat[r["instance_id"]] = cat
    print(f"  Categories seen in CSV: {sorted(cats_seen)}")
    print(f"  Hard + very_hard instance_ids in CSV: {len(id_to_cat)}")

    if not id_to_cat:
        return []

    # Second pass: build an index of every v1 JSON on disk by filename stem
    candidate_roots = [r for r in V1_INSTANCE_ROOTS if r.exists()]
    if not candidate_roots:
        raise FileNotFoundError(
            f"No v1 instance directory found. Tried:\n  " +
            "\n  ".join(str(p) for p in V1_INSTANCE_ROOTS))
    print(f"  Searching for v1 JSONs in: {[str(r) for r in candidate_roots]}")
    stem_to_path: dict[str, Path] = {}
    for root in candidate_roots:
        for p in root.rglob("*.json"):
            # Skip files inside v2 directories
            if "instances_out_v2" in str(p) or "/v2/" in str(p):
                continue
            stem = p.stem
            if stem not in stem_to_path:
                stem_to_path[stem] = p
    print(f"  Indexed {len(stem_to_path)} unique v1 instance files on disk")

    # Match
    matched, missing = [], []
    for iid, cat in id_to_cat.items():
        if iid in stem_to_path:
            matched.append((iid, cat, stem_to_path[iid]))
        else:
            missing.append(iid)
    print(f"  Matched: {len(matched)}, missing on disk: {len(missing)}")
    if missing[:3]:
        print(f"  First 3 missing: {missing[:3]}")
    return sorted(matched, key=lambda x: (x[1], x[0]))


# ----------------------------------------------------------------------
# Single-job runner
# ----------------------------------------------------------------------
def run_one(args) -> dict:
    inst_path_str, instance_id, category, variant, seed = args
    inst_path = Path(inst_path_str)
    inst = read_instance(inst_path)
    items = inst["items"]
    target = TriangularFuzzyNumber(
        T_L=inst["T_L"], T_M=inst["T_M"], T_R=inst["T_R"])
    n = len(items)

    cfg = fhga_config_for_n(n, seed)
    cls = _NoRepairFHGA if variant == "no_repair" else FuzzyHybridGA
    solver = cls(items, target, cfg)
    t0 = time.perf_counter()
    result = solver.run()
    elapsed = time.perf_counter() - t0
    return {
        "instance_id": instance_id,
        "category": category,
        "n": n,
        "variant": variant,
        "seed": seed,
        "mu_star": result.best_mu,
        "time_s": elapsed,
        "fe": result.fitness_evaluations,
        "generations": result.generations_run,
        "wbf_invocations": result.wbf_repair_count,
    }


# ----------------------------------------------------------------------
# Aggregation
# ----------------------------------------------------------------------
def aggregate(rows: list[dict]) -> list[dict]:
    by_iv = {}
    for r in rows:
        key = (r["instance_id"], r["variant"])
        by_iv.setdefault(key, []).append(r)
    out = []
    for (iid, variant), runs in by_iv.items():
        mus = [r["mu_star"] for r in runs]
        ts = [r["time_s"] for r in runs]
        fes = [r["fe"] for r in runs]
        wbfs = [r["wbf_invocations"] for r in runs]
        out.append({
            "instance_id": iid,
            "category": runs[0]["category"],
            "n": runs[0]["n"],
            "variant": variant,
            "k_seeds": len(runs),
            "mean_mu": statistics.mean(mus),
            "min_mu": min(mus),
            "max_mu": max(mus),
            "std_mu": statistics.stdev(mus) if len(mus) > 1 else 0.0,
            "mean_time_s": statistics.mean(ts),
            "mean_fe": statistics.mean(fes),
            "mean_wbf_invocations": statistics.mean(wbfs),
        })
    return sorted(out, key=lambda r: (r["category"], r["instance_id"], r["variant"]))


# ----------------------------------------------------------------------
# Quick analysis printer
# ----------------------------------------------------------------------
def print_quick_analysis(aggregated: list[dict], n_seeds: int):
    full = [r for r in aggregated if r["variant"] == "full"]
    norepair = [r for r in aggregated if r["variant"] == "no_repair"]
    if not full or not norepair:
        print("  (insufficient data for paired analysis)")
        return

    full_by = {r["instance_id"]: r for r in full}
    pairs = []
    for r in norepair:
        if r["instance_id"] in full_by:
            f = full_by[r["instance_id"]]
            pairs.append({
                "iid": r["instance_id"],
                "cat": r["category"],
                "n": r["n"],
                "full_mu": f["mean_mu"],
                "norep_mu": r["mean_mu"],
                "drop": f["mean_mu"] - r["mean_mu"],
                "full_time": f["mean_time_s"],
                "norep_time": r["mean_time_s"],
                "speedup": (f["mean_time_s"] / r["mean_time_s"]
                            if r["mean_time_s"] > 0 else float("nan")),
                "full_wbf": f["mean_wbf_invocations"],
            })

    print(f"\n  Paired (full, no_repair) instances: {len(pairs)}")
    print(f"\n  Aggregate over {len(pairs)} instances × {n_seeds} seeds:")

    by_cat = {}
    for p in pairs:
        by_cat.setdefault(p["cat"], []).append(p)

    print(f"    {'category':<12}{'k':>4}{'full mean':>12}"
          f"{'no_rep mean':>14}{'Δ':>10}{'mean speedup':>14}")
    print(f"    " + "-" * 64)
    for cat in sorted(by_cat):
        ps = by_cat[cat]
        fm = statistics.mean(p["full_mu"] for p in ps)
        nm = statistics.mean(p["norep_mu"] for p in ps)
        sp = statistics.mean(p["speedup"] for p in ps
                             if p["speedup"] == p["speedup"])
        print(f"    {cat:<12}{len(ps):>4}{fm:>12.4f}{nm:>14.4f}"
              f"{fm - nm:>+10.4f}{sp:>13.2f}x")
    fm = statistics.mean(p["full_mu"] for p in pairs)
    nm = statistics.mean(p["norep_mu"] for p in pairs)
    sp = statistics.mean(p["speedup"] for p in pairs
                         if p["speedup"] == p["speedup"])
    print(f"    " + "-" * 64)
    print(f"    {'TOTAL':<12}{len(pairs):>4}{fm:>12.4f}{nm:>14.4f}"
          f"{fm - nm:>+10.4f}{sp:>13.2f}x")

    nonzero = [p for p in pairs if abs(p["drop"]) > 1e-9]
    print(f"\n  Instances with non-zero |Δ|: {len(nonzero)}/{len(pairs)}")
    pairs.sort(key=lambda p: p["drop"], reverse=True)
    print(f"\n  Top 10 instances where removing WBF-Repair hurts most:")
    print(f"    {'Δ':>8}  {'full':>8}  {'norep':>8}  {'cat':<10}  "
          f"{'WBF/run':>10}  {'speedup':>9}  instance_id")
    for p in pairs[:10]:
        print(f"    {p['drop']:>+8.4f}  {p['full_mu']:>8.4f}  "
              f"{p['norep_mu']:>8.4f}  {p['cat']:<10}  "
              f"{p['full_wbf']:>10.0f}  {p['speedup']:>8.2f}x  "
              f"{p['iid']}")
    if any(p["drop"] < -1e-9 for p in pairs):
        print(f"\n  Bottom 10 (where removing WBF-Repair helps, if any):")
        for p in pairs[-10:]:
            print(f"    {p['drop']:>+8.4f}  {p['full_mu']:>8.4f}  "
                  f"{p['norep_mu']:>8.4f}  {p['cat']:<10}  "
                  f"{p['full_wbf']:>10.0f}  {p['speedup']:>8.2f}x  "
                  f"{p['iid']}")


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--dry-run", action="store_true",
                    help="List the matched instances and exit (no runs)")
    args = ap.parse_args()

    print(f"Reading v1 categories from {CSV_PATH}")
    matched = find_hard_v1_instances()
    print(f"\n  Matched instances: {len(matched)}")
    by_cat = {}
    for iid, cat, p in matched:
        by_cat.setdefault(cat, []).append((iid, p))
    for cat in sorted(by_cat):
        print(f"    {cat}: {len(by_cat[cat])}")

    if not matched:
        print("\nNo hard/very_hard instances found. Aborting.")
        return

    if args.dry_run:
        print(f"\n--dry-run set; first 5 matched paths:")
        for iid, cat, p in matched[:5]:
            print(f"  [{cat}] {iid}\n    {p}")
        return

    jobs = []
    for iid, cat, path in matched:
        for variant in ("full", "no_repair"):
            for seed in range(args.n_seeds):
                jobs.append((str(path), iid, cat, variant, seed))
    print(f"\nTotal jobs: {len(jobs)} "
          f"({len(matched)} instances × 2 variants × {args.n_seeds} seeds)")
    print(f"Workers: {N_WORKERS}")

    t0 = time.perf_counter()
    results = []
    with mp.Pool(N_WORKERS) as pool:
        for i, r in enumerate(pool.imap_unordered(run_one, jobs), 1):
            results.append(r)
            if i % 20 == 0 or i == len(jobs):
                print(f"  [{i}/{len(jobs)}] "
                      f"({100 * i / len(jobs):.1f}%) "
                      f"elapsed={time.perf_counter() - t0:.0f}s")
    total = time.perf_counter() - t0
    print(f"\nDone in {total:.0f}s ({total / 60:.1f} min)")

    aggregated = aggregate(results)
    with open(OUT_FILE, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(aggregated[0].keys()))
        w.writeheader()
        w.writerows(aggregated)
    print(f"Wrote {OUT_FILE}")

    print("\n" + "=" * 70)
    print("Quick analysis")
    print("=" * 70)
    print_quick_analysis(aggregated, args.n_seeds)


if __name__ == "__main__":
    mp.freeze_support()
    main()