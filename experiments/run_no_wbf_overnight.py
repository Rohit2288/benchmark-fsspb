"""run_no_wbf_overnight.py — Run FH-GA with WBF-Repair disabled across all corpora.

Background:
  Three ablation experiments (v1 broad, v1 hard, v2 hardest Suite U) have
  established that WBF-Repair contributes no measurable solution quality
  on tested workloads and consumes ~94-98% of FH-GA wallclock. We are
  committing to remove it from the proposed algorithm (Option 2). This
  script produces the headline experimental data for the no-WBF variant,
  paired with the existing canonical results for direct comparison.

Design notes:
  - macOS multiprocessing uses 'spawn' by default, so each worker re-imports
    algorithm.fhga from scratch. Top-level monkey-patches do NOT propagate
    to workers. The fix: patch _wbf_repair INSIDE each worker function,
    before the worker creates any FuzzyHybridGA instance.
  - We use the SAME seeds (0, 1, 2) as the canonical runs. This gives us
    paired data for Wilcoxon signed-rank tests later.
  - We write to *_no_wbf.csv files; canonical CSVs are not touched.
  - We use the existing process_one_* worker functions from the canonical
    drivers, so the no-WBF results are column-identical to canonical
    results and directly substitutable.

Usage (from project root):
    python run_no_wbf_overnight.py                # all 4 corpora
    python run_no_wbf_overnight.py --v2-only      # skip v1
    python run_no_wbf_overnight.py --suites T,A   # specific v2 sub-suites
    python run_no_wbf_overnight.py --dry-run      # show plan, do nothing
"""
from __future__ import annotations
import argparse
import csv
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))


# ----------------------------------------------------------------------
# Worker wrappers
#
# CRITICAL: these run in spawned subprocess. The monkey-patch must happen
# AT THE TOP of each worker call — not in the parent. Spawn does not
# inherit parent process state.
# ----------------------------------------------------------------------
def _patched_v2_worker(args):
    """Wrapper around run_v2_experiments.process_one_v2_instance with WBF disabled."""
    # Patch happens INSIDE the worker process, before any FuzzyHybridGA is created.
    from algorithm.fhga import FuzzyHybridGA
    FuzzyHybridGA._wbf_repair = lambda self, ind: None
    # Now delegate to the original worker
    from run_v2_experiments import process_one_v2_instance
    return process_one_v2_instance(args)


def _patched_v1_worker(args):
    """Wrapper around parallel_experiments.process_one_instance with WBF disabled."""
    from algorithm.fhga import FuzzyHybridGA
    FuzzyHybridGA._wbf_repair = lambda self, ind: None
    from parallel_experiments import process_one_instance
    return process_one_instance(args)


# ----------------------------------------------------------------------
# Sub-suite v2 runner — mirrors run_v2_experiments.run_one_suite but
# uses our patched worker and writes to a *_no_wbf.csv output file.
# ----------------------------------------------------------------------
def run_v2_suite_no_wbf(suite: str, n_seeds: int, n_workers: int,
                        budget_base: int, log_fn) -> int:
    from run_v2_experiments import (
        discover_v2_instances, load_existing, write_csv,
    )

    # discover_v2_instances takes the root containing 'instances/' and itself
    # appends 'instances/suite_<X>'. Pass the parent.
    suite_root = REPO_ROOT / "instances_out_v2"
    expected_path = suite_root / "instances" / f"suite_{suite}"
    if not expected_path.exists():
        log_fn(f"[suite_{suite}] suite directory not found: {expected_path}")
        return 0

    csv_path = REPO_ROOT / "results" / f"experiment_v2_{suite}_no_wbf.csv"
    instance_paths = discover_v2_instances(suite_root, suite)
    log_fn(f"[suite_{suite}] {len(instance_paths)} instances on disk")

    # Resume support: skip instances we've already done
    existing_rows, done_ids = load_existing(csv_path)
    if done_ids:
        log_fn(f"[suite_{suite}] {len(done_ids)} already in "
               f"{csv_path.name}; will skip those")

    to_run = []
    for p in instance_paths:
        # The instance_id is the filename stem
        if p.stem in done_ids:
            continue
        to_run.append((str(p), n_seeds, budget_base))

    log_fn(f"[suite_{suite}] {len(to_run)} jobs to run "
           f"(× {n_workers} workers)")

    if not to_run:
        log_fn(f"[suite_{suite}] nothing to do, skipping")
        return 0

    t0 = time.perf_counter()
    new_rows = list(existing_rows)
    completed = 0
    with mp.Pool(n_workers) as pool:
        for row in pool.imap_unordered(_patched_v2_worker, to_run):
            new_rows.append(row)
            completed += 1
            if completed % 20 == 0 or completed == len(to_run):
                elapsed = time.perf_counter() - t0
                rate = completed / elapsed if elapsed > 0 else 0.0
                eta_s = (len(to_run) - completed) / rate if rate > 0 else 0
                log_fn(f"[suite_{suite}]   [{completed}/{len(to_run)}] "
                       f"({100 * completed / len(to_run):.1f}%) "
                       f"elapsed={elapsed:.0f}s "
                       f"rate={rate:.2f}/s "
                       f"eta={eta_s:.0f}s")
                # Periodic checkpoint write
                write_csv(new_rows, csv_path)
    write_csv(new_rows, csv_path)
    elapsed = time.perf_counter() - t0
    log_fn(f"[suite_{suite}] DONE in {elapsed:.0f}s ({elapsed/60:.1f} min). "
           f"Wrote {csv_path}")
    return len(to_run)


# ----------------------------------------------------------------------
# v1 full-corpus runner — mirrors parallel_experiments.main but uses
# our patched worker and writes to experiment1_no_wbf.csv.
# ----------------------------------------------------------------------
def run_v1_full_no_wbf(n_seeds: int, n_workers: int, budget_base: int,
                       log_fn) -> int:
    from parallel_experiments import (
        load_existing_results, write_csv,
    )
    # Try to find the v1 instance root; the canonical driver uses an internal
    # discover helper. We replicate the discover logic here from the
    # canonical driver's assumption: instances live under instances_out/.
    v1_roots = [
        REPO_ROOT / "instances_out" / "instances",
        REPO_ROOT / "instances_out",
    ]
    v1_root = None
    for r in v1_roots:
        if r.exists():
            v1_root = r
            break
    if v1_root is None:
        log_fn("[v1] could not locate v1 instance directory; "
               "tried: " + ", ".join(str(r) for r in v1_roots))
        return 0

    # Gather all *.json under v1_root, excluding v2 paths if any
    instance_paths = sorted(
        p for p in v1_root.rglob("*.json")
        if "instances_out_v2" not in str(p)
    )
    log_fn(f"[v1] {len(instance_paths)} v1 instances on disk")

    csv_path = REPO_ROOT / "results" / "experiment1_no_wbf.csv"
    existing_rows, done_ids = load_existing_results(csv_path)
    if done_ids:
        log_fn(f"[v1] {len(done_ids)} already in {csv_path.name}; will skip")

    to_run = []
    for p in instance_paths:
        if p.stem in done_ids:
            continue
        to_run.append((str(p), n_seeds, budget_base))

    log_fn(f"[v1] {len(to_run)} jobs to run (× {n_workers} workers)")

    if not to_run:
        log_fn("[v1] nothing to do, skipping")
        return 0

    t0 = time.perf_counter()
    new_rows = list(existing_rows)
    completed = 0
    with mp.Pool(n_workers) as pool:
        for row in pool.imap_unordered(_patched_v1_worker, to_run):
            new_rows.append(row)
            completed += 1
            if completed % 50 == 0 or completed == len(to_run):
                elapsed = time.perf_counter() - t0
                rate = completed / elapsed if elapsed > 0 else 0.0
                eta_s = (len(to_run) - completed) / rate if rate > 0 else 0
                log_fn(f"[v1]   [{completed}/{len(to_run)}] "
                       f"({100 * completed / len(to_run):.1f}%) "
                       f"elapsed={elapsed:.0f}s "
                       f"rate={rate:.2f}/s "
                       f"eta={eta_s:.0f}s")
                write_csv(new_rows, csv_path)
    write_csv(new_rows, csv_path)
    elapsed = time.perf_counter() - t0
    log_fn(f"[v1] DONE in {elapsed:.0f}s ({elapsed/60:.1f} min). "
           f"Wrote {csv_path}")
    return len(to_run)


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-only", action="store_true",
                    help="Skip v1 full-corpus rerun (only v2 sub-suites)")
    ap.add_argument("--v1-only", action="store_true",
                    help="Skip v2 sub-suites (only v1 full corpus)")
    ap.add_argument("--suites", default="T,A,U",
                    help="Which v2 sub-suites to run (comma-separated). "
                         "Default: T,A,U")
    ap.add_argument("--n-seeds", type=int, default=3,
                    help="Number of seeds per instance (default: 3, "
                         "matching canonical runs)")
    ap.add_argument("--n-workers", type=int, default=7,
                    help="Number of parallel workers (default: 7)")
    ap.add_argument("--budget-base", type=int, default=5000,
                    help="FE budget = budget-base * log10(n) per stochastic "
                         "algo (default: 5000, matching canonical)")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print plan but do not execute")
    args = ap.parse_args(argv)

    # Logging
    log_path = REPO_ROOT / "no_wbf_overnight.log"
    log_f = None if args.dry_run else open(log_path, "a", buffering=1)
    def log(msg=""):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line)
        if log_f is not None:
            log_f.write(line + "\n")

    log("=" * 70)
    log("run_no_wbf_overnight.py starting")
    log(f"  n_seeds={args.n_seeds}  n_workers={args.n_workers}  "
        f"budget_base={args.budget_base}")
    log(f"  log file: {log_path}")

    # Build run plan
    plan = []
    if not args.v2_only:
        plan.append(("v1", "full corpus"))
    suites = [s.strip().upper() for s in args.suites.split(",") if s.strip()]
    if not args.v1_only:
        for s in suites:
            if s in ("T", "A", "U"):
                plan.append(("v2", s))
            else:
                log(f"WARN: unknown suite '{s}', skipping")

    log(f"  Plan ({len(plan)} steps):")
    for kind, label in plan:
        log(f"    - {kind} / {label}")

    if args.dry_run:
        log("  --dry-run set, exiting")
        return

    # Execute
    total_t0 = time.perf_counter()
    total_jobs = 0
    for kind, label in plan:
        try:
            if kind == "v1":
                n = run_v1_full_no_wbf(args.n_seeds, args.n_workers,
                                       args.budget_base, log)
            else:  # v2
                n = run_v2_suite_no_wbf(label, args.n_seeds, args.n_workers,
                                        args.budget_base, log)
            total_jobs += n
        except KeyboardInterrupt:
            log(f"INTERRUPTED during {kind}/{label}. Partial CSVs preserved.")
            break
        except Exception as e:
            log(f"ERROR in {kind}/{label}: {type(e).__name__}: {e}")
            import traceback
            log(traceback.format_exc())
            continue

    total = time.perf_counter() - total_t0
    log("=" * 70)
    log(f"ALL DONE: {total_jobs} jobs in {total:.0f}s ({total/60:.1f} min)")
    log("=" * 70)
    if log_f is not None:
        log_f.close()


if __name__ == "__main__":
    mp.freeze_support()
    main()