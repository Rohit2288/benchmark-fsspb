"""Parallel experiments driver — fast variant with live progress + resume.

Optimized for getting publishable results quickly. Key features:
  - Live unbuffered output (so `tee experiments.log` shows progress)
  - Resume from existing experiment1.csv (skips completed instances)
  - Filter by max-n to keep wall time reasonable
  - Checkpoints CSV every 50 instances

Outputs:
  results/experiment1.csv          # one row per instance
  results/summary_comparison.png    # main bar chart
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Set

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_REPO_ROOT))

from algorithm import FHGAConfig, FuzzyHybridGA, TriangularFuzzyNumber
from generator.reference_solvers import (
    alpha_cut_fptas, dp_exact, greedy_center, random_search, vanilla_ga,
)


# ----------------------------------------------------------------------
# Configuration knobs
# ----------------------------------------------------------------------
N_SEEDS = 3                  # 3 seeds = ~30% faster than 5
MAX_N = 200                  # n<=200 finishes in ~2 hours
DP_EXACT_MAX_N = 30
BUDGET_BASE = 5_000


def log(msg: str) -> None:
    """Print and immediately flush to stdout. Works through `tee`."""
    print(msg, flush=True)


@dataclass
class LoadedInstance:
    instance_id: str
    items: List[int]
    target: TriangularFuzzyNumber
    n: int
    distribution: str
    spread_ratio: float
    asymmetry: float
    category: str
    witness_mu: float


def load_instance(path: Path) -> LoadedInstance:
    with open(path) as f:
        inst = json.load(f)
    return LoadedInstance(
        instance_id=inst["instance_id"],
        items=list(inst["items"]),
        target=TriangularFuzzyNumber.from_dict(inst["target"]),
        n=inst["metadata"]["n"],
        distribution=inst["metadata"]["distribution"],
        spread_ratio=inst["metadata"]["spread_ratio"],
        asymmetry=inst["metadata"]["asymmetry"],
        category=inst["difficulty"]["category"],
        witness_mu=inst["witness"]["mu_value"],
    )


def fhga_config_for_n(n: int, seed: int) -> FHGAConfig:
    if n <= 50:
        gens, pop = 40, max(40, 2 * n)
    elif n <= 100:
        gens, pop = 50, max(50, 2 * n)
    elif n <= 200:
        gens, pop = 60, 200
    else:
        gens, pop = 60, 250
    return FHGAConfig(seed=seed, max_generations=gens, pop_size=pop)


# ----------------------------------------------------------------------
# Worker
# ----------------------------------------------------------------------
def process_one_instance(args):
    instance_path_str, n_seeds, budget_base = args
    try:
        inst = load_instance(Path(instance_path_str))
    except Exception as e:
        return {"_error": f"load failed: {e}", "instance_id": instance_path_str}

    n = inst.n
    budget = budget_base * max(1, int(round(math.log10(n))))

    # Deterministic single-shot solvers
    t0 = time.perf_counter()
    gc = greedy_center(inst.items, inst.target)
    gc_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    ac = alpha_cut_fptas(inst.items, inst.target, eps=0.02)
    ac_time = time.perf_counter() - t0

    if n <= DP_EXACT_MAX_N:
        t0 = time.perf_counter()
        dp = dp_exact(inst.items, inst.target)
        dp_time = time.perf_counter() - t0
        dp_mu = dp["mu"] if dp.get("feasible") else float("nan")
    else:
        dp_mu, dp_time = float("nan"), 0.0

    # Stochastic solvers
    rs_mus, vga_mus, fhga_mus = [], [], []
    rs_time = vga_time = fhga_time = 0.0
    for s in range(n_seeds):
        t0 = time.perf_counter()
        r = random_search(inst.items, inst.target, budget=budget, seed=s)
        rs_time += time.perf_counter() - t0
        rs_mus.append(r["mu"])

        t0 = time.perf_counter()
        r = vanilla_ga(inst.items, inst.target, budget=budget, seed=s)
        vga_time += time.perf_counter() - t0
        vga_mus.append(r["mu"])

        cfg = fhga_config_for_n(n, s)
        ga = FuzzyHybridGA(inst.items, inst.target, cfg)
        t0 = time.perf_counter()
        r = ga.run()
        fhga_time += time.perf_counter() - t0
        fhga_mus.append(r.best_mu)

    return {
        "instance_id": inst.instance_id,
        "n": n,
        "distribution": inst.distribution,
        "spread_ratio": inst.spread_ratio,
        "asymmetry": inst.asymmetry,
        "category": inst.category,
        "witness_mu": inst.witness_mu,
        "greedy_mu": gc["mu"], "greedy_time_s": gc_time,
        "random_search_mean_mu": statistics.mean(rs_mus),
        "random_search_best_mu": max(rs_mus),
        "random_search_time_s": rs_time / n_seeds,
        "vanilla_ga_mean_mu": statistics.mean(vga_mus),
        "vanilla_ga_best_mu": max(vga_mus),
        "vanilla_ga_time_s": vga_time / n_seeds,
        "alpha_fptas_mu": ac["mu"], "alpha_fptas_time_s": ac_time,
        "dp_exact_mu": dp_mu, "dp_exact_time_s": dp_time,
        "fhga_mean_mu": statistics.mean(fhga_mus),
        "fhga_best_mu": max(fhga_mus),
        "fhga_std_mu": statistics.pstdev(fhga_mus) if len(fhga_mus) > 1 else 0.0,
        "fhga_time_s": fhga_time / n_seeds,
    }


# ----------------------------------------------------------------------
# Resume support
# ----------------------------------------------------------------------
def load_existing_results(csv_path: Path) -> tuple[List[Dict], Set[str]]:
    """Return (existing rows, set of instance_ids already done)."""
    if not csv_path.exists():
        return [], set()
    try:
        with open(csv_path) as f:
            rows = list(csv.DictReader(f))
        # Convert numeric fields back to floats
        for r in rows:
            for k, v in list(r.items()):
                if k in ("instance_id", "distribution", "category"):
                    continue
                try:
                    r[k] = float(v)
                except (ValueError, TypeError):
                    pass
        ids = {r["instance_id"] for r in rows}
        return rows, ids
    except Exception as e:
        log(f"WARN: couldn't read existing CSV ({e}); starting fresh.")
        return [], set()


# ----------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------
def plot_summary(rows: List[Dict[str, Any]], out_path: Path) -> None:
    algos = [
        ("Greedy", "greedy_mu", "#16a34a"),
        ("RandSearch", "random_search_mean_mu", "#94a3b8"),
        ("VanillaGA", "vanilla_ga_mean_mu", "#ea580c"),
        ("α-FPTAS", "alpha_fptas_mu", "#a855f7"),
        ("FH-GA", "fhga_mean_mu", "#2563eb"),
    ]
    means, stds = [], []
    for _, key, _ in algos:
        vals = []
        for r in rows:
            try:
                v = float(r[key])
                if v == v:
                    vals.append(v)
            except (ValueError, KeyError, TypeError):
                pass
        means.append(statistics.mean(vals) if vals else 0.0)
        stds.append(statistics.pstdev(vals) if len(vals) > 1 else 0.0)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(range(len(algos)), means, yerr=stds, capsize=4,
                  color=[c for _, _, c in algos], edgecolor="black",
                  linewidth=0.5)
    for rect, m in zip(bars, means):
        ax.text(rect.get_x() + rect.get_width() / 2, m + 0.02, f"{m:.3f}",
                ha="center", fontsize=9)
    ax.set_xticks(range(len(algos)))
    ax.set_xticklabels([a for a, _, _ in algos])
    ax.set_ylabel("Mean best satisfaction μ*")
    ax.set_ylim(0, 1.1)
    ax.set_title(f"Main Comparison — Benchmark-FSSP ({len(rows)} instances)")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------
# CSV writer
# ----------------------------------------------------------------------
def write_csv(rows: List[Dict], csv_path: Path) -> None:
    if not rows:
        return
    # Use a stable column order based on a representative row
    fieldnames = list(rows[0].keys())
    # Drop any private fields like _error
    fieldnames = [f for f in fieldnames if not f.startswith("_")]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--instances-root", default="instances_out/instances")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--seeds", type=int, default=N_SEEDS)
    parser.add_argument("--workers", type=int, default=0,
                        help="0 = auto (cpu_count - 1)")
    parser.add_argument("--max-n", type=int, default=MAX_N)
    parser.add_argument("--budget", type=int, default=BUDGET_BASE)
    parser.add_argument("--no-resume", action="store_true",
                        help="Ignore existing CSV; start fresh")
    args = parser.parse_args(argv)

    inst_root = _REPO_ROOT / args.instances_root
    out_dir = _REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "experiment1.csv"

    # --- Discover instances
    log("Scanning instance directory...")
    all_paths = sorted(inst_root.rglob("*.json"))
    if not all_paths:
        log(f"ERROR: no instances in {inst_root}")
        return 1

    log(f"Found {len(all_paths)} instance files. Filtering by n<={args.max_n}...")
    paths = []
    for p in all_paths:
        try:
            with open(p) as f:
                n = json.load(f)["metadata"]["n"]
            if n <= args.max_n:
                paths.append(p)
        except Exception:
            continue
    log(f"After filter: {len(paths)} instances qualify.")

    # --- Resume support
    existing_rows: List[Dict] = []
    done_ids: Set[str] = set()
    if not args.no_resume:
        existing_rows, done_ids = load_existing_results(csv_path)
        if existing_rows:
            log(f"Resume: found {len(existing_rows)} existing results in CSV; "
                f"will skip those instances.")

    # Filter out paths already done
    todo_paths = []
    for p in paths:
        # instance_id = filename stem
        inst_id = p.stem
        if inst_id not in done_ids:
            todo_paths.append(p)

    n_workers = args.workers if args.workers > 0 else max(1, mp.cpu_count() - 1)
    log(f"To process: {len(todo_paths)} instances. Already done: {len(done_ids)}.")
    log(f"Running with {n_workers} workers, {args.seeds} seeds each.")
    log(f"FE budget per algorithm: {args.budget} × log10(n)")
    log("")

    if not todo_paths:
        log("All instances already complete. Regenerating plot and summary only.")
        rows = existing_rows
    else:
        tasks = [(str(p), args.seeds, args.budget) for p in todo_paths]
        rows = list(existing_rows)  # start with what we have
        failed = []
        t0 = time.time()

        with mp.Pool(n_workers) as pool:
            for i, row in enumerate(pool.imap_unordered(process_one_instance, tasks), 1):
                if "_error" in row:
                    failed.append(row)
                    continue
                rows.append(row)
                if i % 5 == 0 or i == len(tasks):
                    elapsed = time.time() - t0
                    rate = i / elapsed if elapsed > 0 else 0
                    eta = (len(tasks) - i) / rate if rate > 0 else 0
                    log(f"  [{i}/{len(tasks)}] "
                        f"{row['instance_id'][:42]:<42} "
                        f"FH-GA μ={row['fhga_mean_mu']:.3f}  "
                        f"rate={rate:.2f}/s ETA={eta/60:.1f}min")
                # Checkpoint every 50 new results
                if i % 50 == 0:
                    write_csv(rows, csv_path)

        if failed:
            log(f"\n{len(failed)} instances failed:")
            for f in failed[:10]:
                log(f"  - {f['instance_id']}: {f['_error']}")

    # Final CSV + plot
    write_csv(rows, csv_path)
    log(f"\nWrote {csv_path} ({len(rows)} rows total)")

    plot_summary(rows, out_dir / "summary_comparison.png")
    log(f"Wrote {out_dir / 'summary_comparison.png'}")

    # Headline summary
    log("\n=== Headline Summary ===")
    algos = [("Greedy", "greedy_mu"),
             ("RandSearch", "random_search_mean_mu"),
             ("VanillaGA", "vanilla_ga_mean_mu"),
             ("α-FPTAS", "alpha_fptas_mu"),
             ("DP-Exact", "dp_exact_mu"),
             ("FH-GA", "fhga_mean_mu")]
    log(f"{'Algorithm':<12}{'mean μ*':>12}{'min μ*':>12}{'std':>10}{'n_valid':>10}")
    log("-" * 56)
    for name, key in algos:
        vals = []
        for r in rows:
            try:
                v = float(r[key])
                if v == v:
                    vals.append(v)
            except (ValueError, KeyError, TypeError):
                pass
        if vals:
            log(f"{name:<12}{statistics.mean(vals):>12.4f}"
                f"{min(vals):>12.4f}{statistics.pstdev(vals):>10.4f}"
                f"{len(vals):>10}")

    log("\n=== Per-Difficulty Breakdown (FH-GA) ===")
    for cat in ("easy", "medium", "hard", "very_hard"):
        cat_rows = [r for r in rows if r.get("category") == cat]
        if not cat_rows:
            continue
        mus = []
        for r in cat_rows:
            try:
                v = float(r["fhga_mean_mu"])
                if v == v:
                    mus.append(v)
            except Exception:
                pass
        if mus:
            log(f"  {cat:<12} n={len(cat_rows):<5} "
                f"FH-GA mean μ*={statistics.mean(mus):.4f}, "
                f"min={min(mus):.4f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())