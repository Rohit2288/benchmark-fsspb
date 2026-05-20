"""run_v2_ablation_focused.py — Focused WBF-Repair ablation on the hardest Suite U instances.

Motivation:
  The v1 ablation (`ablation.csv`, `ablation_targeted.csv`) shows WBF-Repair
  removal causes only a 0.0000-0.0005 mean μ* drop across all difficulty
  strata. Instrumentation data (`experiment2_instrumentation.csv`) shows WBF
  fires aggressively (94% of wallclock) but apparently produces little
  measurable benefit on the v1 benchmark. The hypothesis: WBF's contribution
  is masked by the hybrid initialization + elitist preservation, both of which
  saturate the v1 benchmark.

  Suite U (unreachable-T_M, true optimum < 1 by construction) is a stronger
  test because the hybrid init *cannot* produce a μ=1 candidate — every
  instance forces the algorithm to converge to the actual sub-unity optimum.
  If WBF earns its compute anywhere, it earns it here.

This script:
  1. Reads the Suite U manifest to find the 30 instances with the LOWEST
     true_optimum (hardest constrained problems).
  2. Runs FH-GA in two variants: 'full' (the production algorithm) and
     'no_repair' (WBF-Repair calls become no-ops).
  3. Records mean/min μ* across 5 seeds plus wallclock and FE counts.
  4. Writes results/v2_ablation_focused.csv with columns:
     instance_id, n, distribution, true_optimum, variant, mean_mu, min_mu,
     std_mu, mean_time_s, mean_fe, fhga_matches_true

Usage (from project root):
    python run_v2_ablation_focused.py
"""
from __future__ import annotations
import csv
import json
import sys
import time
import statistics
import multiprocessing as mp
from pathlib import Path
from typing import Optional

# Repo imports — adjust if the project layout differs
sys.path.insert(0, str(Path(__file__).resolve().parent))
from algorithm.fhga import FuzzyHybridGA, FHGAConfig
from algorithm.fuzzy import TriangularFuzzyNumber


REPO_ROOT = Path(__file__).resolve().parent
INSTANCE_DIR = REPO_ROOT / "instances_out_v2" / "instances" / "suite_U"
RESULTS_DIR = REPO_ROOT / "results"
OUT_FILE = RESULTS_DIR / "v2_ablation_focused_v2.csv"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# How many of the hardest Suite U instances to test
N_INSTANCES = 30
N_SEEDS = 5
N_WORKERS = 7


# ----------------------------------------------------------------------
# Patched FHGA: 'no_repair' variant disables WBF by monkey-patching the
# trigger to a no-op. We do not change the algorithm structure — just
# bypass the repair body when variant='no_repair'.
# ----------------------------------------------------------------------
class _NoRepairFHGA(FuzzyHybridGA):
    """FHGA with WBF-Repair disabled. All other behavior is identical."""
    def _wbf_repair(self, ind):
        # No-op: skip the entire repair body.
        return


def fhga_config_for_n(n: int, seed: int) -> FHGAConfig:
    """Match the main experiment driver's config function."""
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


def load_instance(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def find_hardest_suite_u(n_instances: int,
                         min_true_opt: float = 0.5,
                         max_true_opt: float = 0.95) -> list[Path]:
    """Return paths to n_instances Suite U instances in a target true_opt range.

    Default range [0.5, 0.95) excludes:
      - Degenerate instances (true_opt = 0): both variants trivially return 0,
        no discrimination possible.
      - Near-saturation instances (true_opt >= 0.95): the GA finds the optimum
        easily, masking WBF-Repair's contribution.

    Within that range, we pick a SPREAD: the lowest 10, the middle 10
    (around median ≈ 0.7), and the highest 10. This avoids clustering all
    samples at one difficulty level and produces a more representative
    ablation.
    """
    candidates = []
    if not INSTANCE_DIR.exists():
        raise FileNotFoundError(f"Suite U instance directory not found: {INSTANCE_DIR}")
    for inst_path in INSTANCE_DIR.rglob("*.json"):
        try:
            with open(inst_path) as f:
                data = json.load(f)
        except json.JSONDecodeError:
            print(f"  WARN: skipping malformed {inst_path.name}")
            continue
        true_opt = (data.get("metadata", {})
                        .get("construction", {})
                        .get("v2_axes", {})
                        .get("true_optimum_mu"))
        if true_opt is None:
            true_opt = data.get("witness", {}).get("mu_value")
        if true_opt is None:
            continue
        true_opt = float(true_opt)
        if min_true_opt <= true_opt < max_true_opt:
            candidates.append((true_opt, inst_path))
    candidates.sort(key=lambda x: x[0])
    if len(candidates) < n_instances:
        print(f"  WARN: only {len(candidates)} candidates in [{min_true_opt}, "
              f"{max_true_opt}), returning all")
        return [p for _, p in candidates]

    # Spread the selection: bottom third, middle third, top third
    third = n_instances // 3
    rem = n_instances - 3 * third
    L = len(candidates)
    low = candidates[:third]
    mid_start = (L - third - rem) // 2
    mid = candidates[mid_start:mid_start + third + rem]
    high = candidates[-third:]
    selected = low + mid + high
    print(f"  Selected breakdown: {len(low)} low, {len(mid)} mid, "
          f"{len(high)} high")
    print(f"    low range:  [{low[0][0]:.4f}, {low[-1][0]:.4f}]")
    print(f"    mid range:  [{mid[0][0]:.4f}, {mid[-1][0]:.4f}]")
    print(f"    high range: [{high[0][0]:.4f}, {high[-1][0]:.4f}]")
    return [p for _, p in selected]


def run_one(args) -> dict:
    """Run a single (instance, variant, seed) configuration."""
    inst_path_str, variant, seed = args
    inst_path = Path(inst_path_str)
    data = load_instance(inst_path)

    items = data["items"]
    # Nested key path: target.{T_L, T_M, T_R}
    T_L = data["target"]["T_L"]
    T_M = data["target"]["T_M"]
    T_R = data["target"]["T_R"]
    n = len(items)
    target = TriangularFuzzyNumber(T_L=T_L, T_M=T_M, T_R=T_R)

    cfg = fhga_config_for_n(n, seed)
    cls = _NoRepairFHGA if variant == "no_repair" else FuzzyHybridGA
    solver = cls(items, target, cfg)

    t0 = time.perf_counter()
    result = solver.run()
    elapsed = time.perf_counter() - t0

    # True optimum lives at the same nested path
    true_opt = (data.get("metadata", {})
                    .get("construction", {})
                    .get("v2_axes", {})
                    .get("true_optimum_mu", float("nan")))
    dist = data.get("metadata", {}).get("distribution", "?")

    return {
        "instance_id": data["instance_id"],
        "n": n,
        "distribution": dist,
        "true_optimum": true_opt,
        "variant": variant,
        "seed": seed,
        "mu_star": result.best_mu,
        "time_s": elapsed,
        "fe": result.fitness_evaluations,
        "generations": result.generations_run,
        "wbf_invocations": result.wbf_repair_count,
    }


def aggregate(rows: list[dict]) -> list[dict]:
    """Aggregate per-(instance, variant) over seeds."""
    by_iv = {}
    for r in rows:
        key = (r["instance_id"], r["variant"])
        by_iv.setdefault(key, []).append(r)
    out = []
    for (iid, variant), runs in by_iv.items():
        mus = [r["mu_star"] for r in runs]
        ts = [r["time_s"] for r in runs]
        fes = [r["fe"] for r in runs]
        true_opt = runs[0]["true_optimum"]
        matches = sum(1 for m in mus if abs(m - true_opt) < 1e-6)
        out.append({
            "instance_id": iid,
            "n": runs[0]["n"],
            "distribution": runs[0]["distribution"],
            "true_optimum": true_opt,
            "variant": variant,
            "k_seeds": len(runs),
            "mean_mu": statistics.mean(mus),
            "min_mu": min(mus),
            "max_mu": max(mus),
            "std_mu": statistics.stdev(mus) if len(mus) > 1 else 0.0,
            "mean_time_s": statistics.mean(ts),
            "mean_fe": statistics.mean(fes),
            "mean_wbf_invocations": statistics.mean(
                [r["wbf_invocations"] for r in runs]
            ),
            "matches_true": matches,
        })
    return sorted(out, key=lambda r: (r["instance_id"], r["variant"]))


def _read_true_optimum(path: Path) -> float:
    """Read true_optimum_mu from the nested instance JSON structure."""
    with open(path) as f:
        data = json.load(f)
    return float((data.get("metadata", {})
                      .get("construction", {})
                      .get("v2_axes", {})
                      .get("true_optimum_mu"))
                 or data.get("witness", {}).get("mu_value"))


def main():
    print(f"Searching for Suite U instances at {INSTANCE_DIR}")
    hardest = find_hardest_suite_u(N_INSTANCES)
    print(f"Selected {len(hardest)} hardest Suite U instances "
          f"(lowest true_optimum_mu).")
    if hardest:
        opts = [_read_true_optimum(p) for p in hardest]
        print(f"  True optimum range: {min(opts):.4f} – {max(opts):.4f}")

    # Build work queue: every (instance, variant, seed) is one job
    jobs = []
    for inst_path in hardest:
        for variant in ("full", "no_repair"):
            for seed in range(N_SEEDS):
                jobs.append((str(inst_path), variant, seed))
    print(f"Total jobs: {len(jobs)} "
          f"({len(hardest)} instances × 2 variants × {N_SEEDS} seeds)")

    t0 = time.perf_counter()
    if N_WORKERS > 1:
        with mp.Pool(N_WORKERS) as pool:
            results = []
            for i, r in enumerate(pool.imap_unordered(run_one, jobs), 1):
                results.append(r)
                if i % 20 == 0 or i == len(jobs):
                    print(f"  [{i}/{len(jobs)}] "
                          f"({100*i/len(jobs):.1f}%) "
                          f"elapsed={time.perf_counter()-t0:.0f}s")
    else:
        results = []
        for i, j in enumerate(jobs, 1):
            r = run_one(j)
            results.append(r)
            print(f"  [{i}/{len(jobs)}] {r['instance_id']} "
                  f"variant={r['variant']} seed={r['seed']} "
                  f"μ={r['mu_star']:.4f}")
    total_elapsed = time.perf_counter() - t0
    print(f"\nDone in {total_elapsed:.0f}s "
          f"({total_elapsed/60:.1f} min)")

    # Aggregate over seeds
    aggregated = aggregate(results)
    if not aggregated:
        print("ERROR: no rows aggregated")
        return
    with open(OUT_FILE, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(aggregated[0].keys()))
        w.writeheader()
        w.writerows(aggregated)
    print(f"\nWrote {OUT_FILE}")

    # Print a quick on-screen analysis
    print(f"\n{'='*70}\nQuick analysis\n{'='*70}")
    full = [r for r in aggregated if r["variant"] == "full"]
    norepair = [r for r in aggregated if r["variant"] == "no_repair"]
    if full and norepair:
        mean_full = statistics.mean(r["mean_mu"] for r in full)
        mean_no = statistics.mean(r["mean_mu"] for r in norepair)
        match_full = sum(r["matches_true"] for r in full)
        match_no = sum(r["matches_true"] for r in norepair)
        seeds_total = N_SEEDS * len(full)
        print(f"\n  Aggregate over {len(full)} instances × {N_SEEDS} seeds:")
        print(f"    full:      mean μ* = {mean_full:.4f}   "
              f"matches true = {match_full}/{seeds_total} "
              f"({100*match_full/seeds_total:.1f}%)")
        print(f"    no_repair: mean μ* = {mean_no:.4f}   "
              f"matches true = {match_no}/{seeds_total} "
              f"({100*match_no/seeds_total:.1f}%)")
        print(f"    Δ = {mean_full - mean_no:+.4f}")

        # Per-instance pairs sorted by drop
        print(f"\n  Instances where WBF-Repair removal hurts most (top 10):")
        full_by_iid = {r["instance_id"]: r for r in full}
        drops = []
        for r in norepair:
            iid = r["instance_id"]
            if iid in full_by_iid:
                drop = full_by_iid[iid]["mean_mu"] - r["mean_mu"]
                drops.append((drop, iid, full_by_iid[iid]["mean_mu"],
                              r["mean_mu"], r["true_optimum"]))
        drops.sort(reverse=True)
        print(f"    {'drop':>8}  {'full':>8}  {'no_rep':>8}  {'true_opt':>10}  instance_id")
        for drop, iid, mf, mn, to in drops[:10]:
            print(f"    {drop:>+8.4f}  {mf:>8.4f}  {mn:>8.4f}  {to:>10.4f}  {iid}")


if __name__ == "__main__":
    mp.freeze_support()
    main()