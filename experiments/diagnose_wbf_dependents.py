"""diagnose_wbf_dependents.py — Characterize the v1 instances where WBF-Repair matters.

Reads results/experiment1.csv and results/experiment1_no_wbf.csv,
finds instances where canonical FH-GA mean μ* exceeds no-WBF mean μ* by
more than 1e-4, and characterizes them by:
  - distribution
  - n
  - spread_ratio
  - asymmetry
  - category (canonical difficulty label)
  - magnitude of the drop

This tells us whether the affected instances cluster in a specific
sub-class (supporting an honest "WBF helps adversarial instances"
framing) or are scattered (in which case the story is more nuanced).

Usage (from project root):
    python diagnose_wbf_dependents.py
"""
import csv
import statistics
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
CANONICAL = REPO_ROOT / "results" / "experiment1.csv"
NO_WBF = REPO_ROOT / "results" / "experiment1_no_wbf.csv"
DROP_THRESHOLD = 1e-4


def load(path):
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            out[r["instance_id"]] = r
    return out


def parse_instance_id(iid: str) -> dict:
    """fsspb-<dist>-n<N>-d<d_code>-<asym>-s<seed> → fields."""
    parts = iid.split("-")
    out = {}
    if len(parts) >= 2 and parts[0] == "fsspb":
        # Multiple parts may make up the dist (e.g. heavy_tail, hard_ssp)
        # Find the part that starts with "n"
        try:
            n_idx = next(i for i, p in enumerate(parts) if p.startswith("n")
                         and p[1:].isdigit())
        except StopIteration:
            return {}
        out["distribution"] = "-".join(parts[1:n_idx])
        out["n"] = int(parts[n_idx][1:])
        # d_code at parts[n_idx+1], asym at parts[n_idx+2], seed at parts[n_idx+3]
        if len(parts) > n_idx + 1 and parts[n_idx + 1].startswith("d"):
            out["d_code"] = parts[n_idx + 1][1:]
        if len(parts) > n_idx + 2:
            out["asym_code"] = parts[n_idx + 2]
        if len(parts) > n_idx + 3 and parts[n_idx + 3].startswith("s"):
            out["seed_code"] = parts[n_idx + 3][1:]
    return out


def main():
    canon = load(CANONICAL)
    nowbf = load(NO_WBF)
    paired = sorted(set(canon) & set(nowbf))
    print(f"Paired instances: {len(paired)}")

    # Identify the FH-GA column
    sample = canon[paired[0]]
    fh_mu_col = next(c for c in sample if c.lower() == "fhga_mean_mu")
    fh_time_col = next(c for c in sample if c.lower() == "fhga_time_s")
    print(f"FH-GA mu column: {fh_mu_col}")
    print(f"FH-GA time column: {fh_time_col}")

    drops = []
    for iid in paired:
        try:
            cm = float(canon[iid][fh_mu_col])
            nm = float(nowbf[iid][fh_mu_col])
            if cm == cm and nm == nm:
                drops.append({
                    "instance_id": iid,
                    "drop": cm - nm,
                    "canon_mu": cm,
                    "nowbf_mu": nm,
                    "canon_time": float(canon[iid][fh_time_col]),
                    "nowbf_time": float(nowbf[iid][fh_time_col]),
                    "category": canon[iid].get("category", "?"),
                    **parse_instance_id(iid),
                })
        except (ValueError, KeyError, StopIteration):
            continue
    drops.sort(key=lambda d: d["drop"], reverse=True)

    # Affected = where canonical beats no-WBF by > threshold
    affected = [d for d in drops if d["drop"] > DROP_THRESHOLD]
    print(f"\n{'='*70}")
    print(f"INSTANCES WHERE WBF-REPAIR MATTERS (canonical > no_wbf by > {DROP_THRESHOLD})")
    print(f"{'='*70}")
    print(f"Total affected: {len(affected)} of {len(drops)} "
          f"({100*len(affected)/len(drops):.1f}%)")

    if not affected:
        print("No affected instances. WBF-Repair is uniformly redundant.")
        return

    # Distribution by distribution
    print(f"\nBy distribution:")
    by_dist = Counter(d["distribution"] for d in affected)
    by_dist_total = Counter(d["distribution"] for d in drops)
    print(f"  {'distribution':<22}{'affected':>10}{'total':>10}{'rate':>10}")
    for dist in sorted(by_dist_total):
        a = by_dist.get(dist, 0)
        t = by_dist_total[dist]
        rate = 100 * a / t if t > 0 else 0
        print(f"  {dist:<22}{a:>10}{t:>10}{rate:>9.1f}%")

    # By n
    print(f"\nBy n:")
    by_n = Counter(d["n"] for d in affected if "n" in d)
    by_n_total = Counter(d["n"] for d in drops if "n" in d)
    print(f"  {'n':<8}{'affected':>10}{'total':>10}{'rate':>10}")
    for n in sorted(by_n_total):
        a = by_n.get(n, 0)
        t = by_n_total[n]
        rate = 100 * a / t if t > 0 else 0
        print(f"  {n:<8}{a:>10}{t:>10}{rate:>9.1f}%")

    # By category
    print(f"\nBy category:")
    by_cat = Counter(d["category"] for d in affected)
    by_cat_total = Counter(d["category"] for d in drops)
    print(f"  {'category':<14}{'affected':>10}{'total':>10}{'rate':>10}")
    for cat in sorted(by_cat_total):
        a = by_cat.get(cat, 0)
        t = by_cat_total[cat]
        rate = 100 * a / t if t > 0 else 0
        print(f"  {cat:<14}{a:>10}{t:>10}{rate:>9.1f}%")

    # By (distribution, n) — the sharpest view
    print(f"\nBy (distribution, n) — only cells with affected rate > 5% are shown:")
    cells = defaultdict(lambda: {"affected": 0, "total": 0})
    for d in drops:
        if "n" not in d: continue
        cells[(d["distribution"], d["n"])]["total"] += 1
    for d in affected:
        if "n" not in d: continue
        cells[(d["distribution"], d["n"])]["affected"] += 1
    print(f"  {'distribution':<22}{'n':>6}{'affected':>12}{'total':>10}{'rate':>10}")
    interesting_cells = []
    for (dist, n), s in cells.items():
        if s["total"] > 0:
            rate = 100 * s["affected"] / s["total"]
            if rate > 5.0:
                interesting_cells.append((dist, n, s["affected"], s["total"], rate))
    interesting_cells.sort(key=lambda x: -x[4])
    for dist, n, a, t, rate in interesting_cells:
        print(f"  {dist:<22}{n:>6}{a:>12}{t:>10}{rate:>9.1f}%")

    # Drop magnitude distribution
    print(f"\nDrop magnitude distribution (over {len(affected)} affected):")
    drop_vals = [d["drop"] for d in affected]
    print(f"  mean:    {statistics.mean(drop_vals):.4f}")
    print(f"  median:  {statistics.median(drop_vals):.4f}")
    print(f"  max:     {max(drop_vals):.4f}")
    print(f"  95th %:  {sorted(drop_vals)[int(0.95 * len(drop_vals))]:.4f}")
    print(f"  # drops > 0.01:  {sum(1 for d in drop_vals if d > 0.01)}")
    print(f"  # drops > 0.005: {sum(1 for d in drop_vals if d > 0.005)}")
    print(f"  # drops > 0.001: {sum(1 for d in drop_vals if d > 0.001)}")

    # Speedup on affected vs non-affected
    print(f"\nSpeedup analysis:")
    affected_speedups = [d["canon_time"] / d["nowbf_time"]
                         for d in affected if d["nowbf_time"] > 0]
    nonaffected = [d for d in drops if d["drop"] <= DROP_THRESHOLD]
    nonaff_speedups = [d["canon_time"] / d["nowbf_time"]
                       for d in nonaffected if d["nowbf_time"] > 0]
    if affected_speedups:
        print(f"  Affected instances mean speedup:     "
              f"{statistics.mean(affected_speedups):.2f}x")
    if nonaff_speedups:
        print(f"  Non-affected instances mean speedup: "
              f"{statistics.mean(nonaff_speedups):.2f}x")

    # Top 20 drops in detail
    print(f"\nTop 20 individual drops:")
    print(f"  {'drop':>8}  {'canon':>8}  {'nowbf':>8}  "
          f"{'dist':<22}{'n':>5} {'cat':<10}")
    for d in affected[:20]:
        print(f"  {d['drop']:>+8.4f}  {d['canon_mu']:>8.4f}  {d['nowbf_mu']:>8.4f}  "
              f"{d.get('distribution', '?'):<22}{d.get('n', 0):>5} "
              f"{d.get('category', '?'):<10}")


if __name__ == "__main__":
    main()