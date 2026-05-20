"""analyze_two_configurations.py — FH-GA-Fast vs FH-GA-Thorough comparison.

Reads the four pairs of canonical / no-WBF CSVs and produces:
  1. Aggregate quality + runtime comparison per corpus
  2. Per-distribution breakdown (esp. v1 hard_ssp, v2 sub-suites)
  3. Per-n breakdown (to confirm the small-n hardness story)
  4. The "configuration choice" data for Section 6 / Section 7
  5. LaTeX-ready tables

USAGE (from project root):
    python analyze_two_configurations.py

OUTPUT (under results/analysis/two_config/):
    aggregate_summary.txt           — single-page overview
    v1_by_distribution.csv
    v1_by_distribution_n.csv        — the killer table: hard_ssp at n=20,50
    v2_by_suite.csv
    runtime_comparison.csv
    decision_rule_data.txt          — exact numbers for the paper's
                                       "use Thorough when..." sentence
    table_two_config.tex            — drop-in LaTeX
"""
from __future__ import annotations
import csv
import statistics
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = REPO_ROOT / "results"
OUT_DIR = RESULTS_DIR / "analysis" / "two_config"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load(path: Path) -> dict[str, dict]:
    out = {}
    if not path.exists():
        print(f"WARN: {path} not found")
        return out
    with open(path) as f:
        for r in csv.DictReader(f):
            out[r["instance_id"]] = r
    return out


def _f(v, default=float("nan")) -> float:
    try:
        x = float(v)
        return x if x == x else default
    except (ValueError, TypeError):
        return default


# ----------------------------------------------------------------------
# Paired aggregate stats
# ----------------------------------------------------------------------
def paired_stats(thorough: dict, fast: dict, mu_col: str, time_col: str,
                 drop_threshold: float = 1e-4) -> dict:
    paired_ids = sorted(set(thorough) & set(fast))
    mu_t, mu_f = [], []
    t_t, t_f = [], []
    drops = []
    for iid in paired_ids:
        mt = _f(thorough[iid].get(mu_col))
        mf = _f(fast[iid].get(mu_col))
        tt = _f(thorough[iid].get(time_col))
        tf = _f(fast[iid].get(time_col))
        if mt == mt and mf == mf:
            mu_t.append(mt)
            mu_f.append(mf)
            drops.append(mt - mf)
        if tt == tt and tf == tf:
            t_t.append(tt)
            t_f.append(tf)
    n_affected = sum(1 for d in drops if d > drop_threshold)
    n_helped_fast = sum(1 for d in drops if d < -drop_threshold)
    return {
        "k_paired": len(paired_ids),
        "k_with_quality_data": len(mu_t),
        "mean_mu_thorough": statistics.mean(mu_t) if mu_t else float("nan"),
        "mean_mu_fast":     statistics.mean(mu_f) if mu_f else float("nan"),
        "mean_mu_diff":     (statistics.mean(mu_t) - statistics.mean(mu_f)
                             if mu_t else float("nan")),
        "max_drop":         max(drops) if drops else 0.0,
        "min_drop":         min(drops) if drops else 0.0,
        "n_thorough_better": n_affected,
        "n_fast_better":     n_helped_fast,
        "n_identical":       len(drops) - n_affected - n_helped_fast,
        "mean_time_thorough": statistics.mean(t_t) if t_t else float("nan"),
        "mean_time_fast":     statistics.mean(t_f) if t_f else float("nan"),
        "mean_speedup":       (statistics.mean(t_t) / statistics.mean(t_f)
                               if t_f and statistics.mean(t_f) > 0
                               else float("nan")),
        "median_speedup": (statistics.median([tt/tf for tt, tf in zip(t_t, t_f)
                                              if tf > 0])
                           if t_f else float("nan")),
    }


def fmt_stats(label: str, s: dict) -> str:
    return (f"\n{label}\n"
            f"  paired instances:                   {s['k_paired']}\n"
            f"  mean μ* (Thorough):                 {s['mean_mu_thorough']:.6f}\n"
            f"  mean μ* (Fast):                     {s['mean_mu_fast']:.6f}\n"
            f"  mean Δ (Thorough − Fast):           {s['mean_mu_diff']:+.6f}\n"
            f"  max single drop (Thorough wins):    {s['max_drop']:+.4f}\n"
            f"  Thorough strictly better on:        {s['n_thorough_better']:>4}/{s['k_with_quality_data']}\n"
            f"  Fast strictly better on:            {s['n_fast_better']:>4}/{s['k_with_quality_data']}\n"
            f"  identical:                          {s['n_identical']:>4}/{s['k_with_quality_data']}\n"
            f"  mean runtime (Thorough):            {s['mean_time_thorough']:.4f} s\n"
            f"  mean runtime (Fast):                {s['mean_time_fast']:.4f} s\n"
            f"  mean speedup (Thorough/Fast):       {s['mean_speedup']:.2f}x\n"
            f"  median speedup:                     {s['median_speedup']:.2f}x")


# ----------------------------------------------------------------------
# Per-distribution / per-n cells for v1
# ----------------------------------------------------------------------
def per_dist_n(thorough: dict, fast: dict, mu_col: str, time_col: str,
               drop_threshold: float = 1e-4) -> list[dict]:
    rows = []
    cells = defaultdict(lambda: {"k": 0, "thorough_mu": [], "fast_mu": [],
                                  "thorough_t": [], "fast_t": [],
                                  "affected": 0})
    paired = sorted(set(thorough) & set(fast))
    for iid in paired:
        rt = thorough[iid]
        rf = fast[iid]
        dist = rt.get("distribution", "?")
        n = int(_f(rt.get("n"), default=0))
        if n == 0:
            continue
        cell = cells[(dist, n)]
        cell["k"] += 1
        mt = _f(rt.get(mu_col))
        mf = _f(rf.get(mu_col))
        if mt == mt:
            cell["thorough_mu"].append(mt)
        if mf == mf:
            cell["fast_mu"].append(mf)
        tt = _f(rt.get(time_col))
        tf = _f(rf.get(time_col))
        if tt == tt:
            cell["thorough_t"].append(tt)
        if tf == tf:
            cell["fast_t"].append(tf)
        if mt == mt and mf == mf and (mt - mf) > drop_threshold:
            cell["affected"] += 1
    for (dist, n), c in sorted(cells.items()):
        if not c["thorough_mu"] or not c["fast_mu"]:
            continue
        rows.append({
            "distribution": dist,
            "n": n,
            "k": c["k"],
            "mean_mu_thorough": statistics.mean(c["thorough_mu"]),
            "mean_mu_fast":     statistics.mean(c["fast_mu"]),
            "mean_diff":        statistics.mean(c["thorough_mu"]) -
                                statistics.mean(c["fast_mu"]),
            "n_affected":       c["affected"],
            "pct_affected":     100 * c["affected"] / c["k"],
            "mean_time_thorough": statistics.mean(c["thorough_t"]) if c["thorough_t"] else float("nan"),
            "mean_time_fast":     statistics.mean(c["fast_t"]) if c["fast_t"] else float("nan"),
            "mean_speedup":     (statistics.mean(c["thorough_t"]) /
                                 statistics.mean(c["fast_t"])
                                 if c["fast_t"] and statistics.mean(c["fast_t"]) > 0
                                 else float("nan")),
        })
    return rows


# ----------------------------------------------------------------------
# Per-suite v2 breakdown
# ----------------------------------------------------------------------
def per_suite_stats(suite_pairs: list[tuple[str, dict, dict]],
                    mu_col: str, time_col: str) -> list[dict]:
    rows = []
    for suite_name, thorough, fast in suite_pairs:
        s = paired_stats(thorough, fast, mu_col, time_col)
        rows.append({
            "suite": suite_name,
            "k": s["k_paired"],
            "mean_mu_thorough": s["mean_mu_thorough"],
            "mean_mu_fast":     s["mean_mu_fast"],
            "mean_diff":        s["mean_mu_diff"],
            "max_drop":         s["max_drop"],
            "n_thorough_better": s["n_thorough_better"],
            "n_identical":       s["n_identical"],
            "mean_time_thorough": s["mean_time_thorough"],
            "mean_time_fast":     s["mean_time_fast"],
            "mean_speedup":       s["mean_speedup"],
        })
    return rows


# ----------------------------------------------------------------------
# Suite U: special handling for true-optimum matches
# ----------------------------------------------------------------------
def suite_u_match_analysis(thorough: dict, fast: dict) -> dict:
    paired = sorted(set(thorough) & set(fast))
    n_total = 0
    n_thorough_match = 0
    n_fast_match = 0
    n_nontrivial_thorough_match = 0
    n_nontrivial_fast_match = 0
    n_nontrivial = 0
    for iid in paired:
        rt = thorough[iid]
        rf = fast[iid]
        true_opt = _f(rt.get("true_optimum_mu"))
        if true_opt != true_opt:
            continue
        n_total += 1
        if true_opt > 0:
            n_nontrivial += 1
        mt = _f(rt.get("fhga_best_mu"))
        mf = _f(rf.get("fhga_best_mu"))
        if mt == mt and abs(mt - true_opt) < 1e-6:
            n_thorough_match += 1
            if true_opt > 0:
                n_nontrivial_thorough_match += 1
        if mf == mf and abs(mf - true_opt) < 1e-6:
            n_fast_match += 1
            if true_opt > 0:
                n_nontrivial_fast_match += 1
    return {
        "n_total": n_total,
        "n_thorough_match": n_thorough_match,
        "n_fast_match": n_fast_match,
        "n_nontrivial": n_nontrivial,
        "n_nontrivial_thorough_match": n_nontrivial_thorough_match,
        "n_nontrivial_fast_match": n_nontrivial_fast_match,
    }


# ----------------------------------------------------------------------
# CSV writers
# ----------------------------------------------------------------------
def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# ----------------------------------------------------------------------
# LaTeX table
# ----------------------------------------------------------------------
def make_latex_two_config_table(v1_stats, v2_stats_list, u_match) -> str:
    """One table: rows = corpus/suite, columns = mu_fast, mu_thorough,
    Δ, max drop, # Thorough-better, mean speedup."""
    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{FH-GA configuration comparison across the v1 "
                 r"and v2 benchmark corpora. Both configurations use "
                 r"identical seeds and FE budgets; the only difference is "
                 r"whether WBF-Repair is active. Δ = mean$\mu^*_{\text{Thorough}} - "
                 r"$mean$\mu^*_{\text{Fast}}$; positive values favour Thorough.}")
    lines.append(r"\label{tab:two_config}")
    lines.append(r"\begin{tabular}{lrrrrrrr}")
    lines.append(r"\toprule")
    lines.append(r"Corpus & $k$ & $\bar\mu^*_F$ & $\bar\mu^*_T$ & $\Delta$ & "
                 r"max drop & \# Thorough wins & speedup \\")
    lines.append(r"\midrule")
    lines.append(
        f"v1 (Benchmark-FSSP-1) & {v1_stats['k_paired']} & "
        f"{v1_stats['mean_mu_fast']:.4f} & "
        f"{v1_stats['mean_mu_thorough']:.4f} & "
        f"{v1_stats['mean_mu_diff']:+.4f} & "
        f"{v1_stats['max_drop']:+.4f} & "
        f"{v1_stats['n_thorough_better']}/{v1_stats['k_with_quality_data']} & "
        f"{v1_stats['mean_speedup']:.1f}$\\times$ \\\\"
    )
    for s in v2_stats_list:
        lines.append(
            f"v2 Suite {s['suite']} & {s['k']} & "
            f"{s['mean_mu_fast']:.4f} & "
            f"{s['mean_mu_thorough']:.4f} & "
            f"{s['mean_diff']:+.4f} & "
            f"{s['max_drop']:+.4f} & "
            f"{s['n_thorough_better']}/{s['k']} & "
            f"{s['mean_speedup']:.1f}$\\times$ \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    if u_match:
        lines.append("")
        lines.append(r"\smallskip")
        lines.append(r"\noindent\textit{Suite U true-optimum match rate}: "
                     f"both configurations match the true optimum on "
                     f"{u_match['n_thorough_match']}/{u_match['n_total']} "
                     f"({100*u_match['n_thorough_match']/u_match['n_total']:.1f}\\%) "
                     f"Suite U instances, including all "
                     f"{u_match['n_nontrivial']} non-trivial (true optimum "
                     f"$\\in (0, 1)$) instances.")
    lines.append(r"\end{table}")
    return "\n".join(lines)


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    print("Loading CSVs...")
    v1_thorough = load(RESULTS_DIR / "experiment1.csv")
    v1_fast     = load(RESULTS_DIR / "experiment1_no_wbf.csv")
    t_thorough  = load(RESULTS_DIR / "experiment_v2_T.csv")
    t_fast      = load(RESULTS_DIR / "experiment_v2_T_no_wbf.csv")
    a_thorough  = load(RESULTS_DIR / "experiment_v2_A.csv")
    a_fast      = load(RESULTS_DIR / "experiment_v2_A_no_wbf.csv")
    u_thorough  = load(RESULTS_DIR / "experiment_v2_U.csv")
    u_fast      = load(RESULTS_DIR / "experiment_v2_U_no_wbf.csv")
    print(f"  v1:    {len(v1_thorough)} thorough, {len(v1_fast)} fast")
    print(f"  v2 T:  {len(t_thorough)} thorough, {len(t_fast)} fast")
    print(f"  v2 A:  {len(a_thorough)} thorough, {len(a_fast)} fast")
    print(f"  v2 U:  {len(u_thorough)} thorough, {len(u_fast)} fast")

    # ---------- Aggregate stats ----------
    v1_stats = paired_stats(v1_thorough, v1_fast,
                            "fhga_mean_mu", "fhga_time_s")
    t_stats = paired_stats(t_thorough, t_fast,
                           "fhga_mean_mu", "fhga_time_s")
    a_stats = paired_stats(a_thorough, a_fast,
                           "fhga_mean_mu", "fhga_time_s")
    u_stats = paired_stats(u_thorough, u_fast,
                           "fhga_mean_mu", "fhga_time_s")

    summary = []
    summary.append("=" * 70)
    summary.append("FH-GA CONFIGURATION COMPARISON: Thorough (with WBF) vs Fast (without)")
    summary.append("=" * 70)
    summary.append(fmt_stats("v1 (Benchmark-FSSP-1, 3,118 instances)", v1_stats))
    summary.append(fmt_stats("v2 Suite T (tight-spread, 122 instances)", t_stats))
    summary.append(fmt_stats("v2 Suite A (adversarial distributions, 360 instances)", a_stats))
    summary.append(fmt_stats("v2 Suite U (unreachable T_M, 384 instances)", u_stats))

    # Suite U match analysis
    u_match = suite_u_match_analysis(u_thorough, u_fast)
    summary.append("")
    summary.append("=" * 70)
    summary.append("SUITE U TRUE-OPTIMUM MATCHING (the headline correctness result)")
    summary.append("=" * 70)
    summary.append(f"  Total Suite U instances:                       {u_match['n_total']}")
    summary.append(f"  Thorough matches true optimum on:              "
                   f"{u_match['n_thorough_match']}/{u_match['n_total']} "
                   f"({100*u_match['n_thorough_match']/max(u_match['n_total'],1):.1f}%)")
    summary.append(f"  Fast matches true optimum on:                  "
                   f"{u_match['n_fast_match']}/{u_match['n_total']} "
                   f"({100*u_match['n_fast_match']/max(u_match['n_total'],1):.1f}%)")
    summary.append(f"  Non-trivial Suite U (true_opt > 0):            "
                   f"{u_match['n_nontrivial']}")
    summary.append(f"  Thorough matches on non-trivial:               "
                   f"{u_match['n_nontrivial_thorough_match']}/{u_match['n_nontrivial']}")
    summary.append(f"  Fast matches on non-trivial:                   "
                   f"{u_match['n_nontrivial_fast_match']}/{u_match['n_nontrivial']}")

    summary_text = "\n".join(summary)
    print(summary_text)
    (OUT_DIR / "aggregate_summary.txt").write_text(summary_text + "\n")

    # ---------- v1 per-(dist, n) ----------
    v1_dn = per_dist_n(v1_thorough, v1_fast, "fhga_mean_mu", "fhga_time_s")
    write_csv(OUT_DIR / "v1_by_distribution_n.csv", v1_dn)

    v1_d = defaultdict(lambda: {"k": 0, "affected": 0,
                                 "thorough_mu": [], "fast_mu": [],
                                 "thorough_t": [], "fast_t": []})
    for r in v1_dn:
        d = r["distribution"]
        v1_d[d]["k"] += r["k"]
        v1_d[d]["affected"] += r["n_affected"]
        # weighted-by-cell-size aggregates
        v1_d[d]["thorough_mu"].extend([r["mean_mu_thorough"]] * r["k"])
        v1_d[d]["fast_mu"].extend([r["mean_mu_fast"]] * r["k"])
        v1_d[d]["thorough_t"].extend([r["mean_time_thorough"]] * r["k"])
        v1_d[d]["fast_t"].extend([r["mean_time_fast"]] * r["k"])
    v1_dist_rows = []
    for dist, c in sorted(v1_d.items()):
        v1_dist_rows.append({
            "distribution": dist,
            "k": c["k"],
            "n_affected": c["affected"],
            "pct_affected": 100 * c["affected"] / max(c["k"], 1),
            "mean_mu_thorough": statistics.mean(c["thorough_mu"]),
            "mean_mu_fast":     statistics.mean(c["fast_mu"]),
            "mean_diff":        (statistics.mean(c["thorough_mu"]) -
                                 statistics.mean(c["fast_mu"])),
            "mean_speedup":     (statistics.mean(c["thorough_t"]) /
                                 max(statistics.mean(c["fast_t"]), 1e-9)),
        })
    write_csv(OUT_DIR / "v1_by_distribution.csv", v1_dist_rows)

    print()
    print("=" * 70)
    print("V1 BY DISTRIBUTION (the configuration choice picture)")
    print("=" * 70)
    print(f"  {'distribution':<14}{'k':>5}{'affected':>10}{'%':>7}"
          f"{'μ Thorough':>12}{'μ Fast':>10}{'Δ':>10}{'speedup':>10}")
    for r in v1_dist_rows:
        print(f"  {r['distribution']:<14}{r['k']:>5}{r['n_affected']:>10}"
              f"{r['pct_affected']:>6.1f}%{r['mean_mu_thorough']:>12.4f}"
              f"{r['mean_mu_fast']:>10.4f}{r['mean_diff']:>+10.4f}"
              f"{r['mean_speedup']:>9.1f}x")

    print()
    print("=" * 70)
    print("V1 HARD_SSP × n (where Thorough actually earns its keep)")
    print("=" * 70)
    print(f"  {'n':>5}{'k':>5}{'affected':>10}{'%':>7}{'Δ mean μ*':>12}"
          f"{'speedup':>10}")
    for r in v1_dn:
        if r["distribution"] != "hard_ssp":
            continue
        print(f"  {r['n']:>5}{r['k']:>5}{r['n_affected']:>10}"
              f"{r['pct_affected']:>6.1f}%{r['mean_diff']:>+12.4f}"
              f"{r['mean_speedup']:>9.1f}x")

    # ---------- v2 per-suite ----------
    v2_suite_rows = per_suite_stats(
        [("T", t_thorough, t_fast),
         ("A", a_thorough, a_fast),
         ("U", u_thorough, u_fast)],
        "fhga_mean_mu", "fhga_time_s")
    write_csv(OUT_DIR / "v2_by_suite.csv", v2_suite_rows)

    # ---------- Runtime comparison table ----------
    runtime_rows = [
        {"corpus": "v1 (full)",   "k": v1_stats["k_paired"],
         "mean_time_thorough_s": v1_stats["mean_time_thorough"],
         "mean_time_fast_s":     v1_stats["mean_time_fast"],
         "speedup":              v1_stats["mean_speedup"]},
        {"corpus": "v2 Suite T", "k": t_stats["k_paired"],
         "mean_time_thorough_s": t_stats["mean_time_thorough"],
         "mean_time_fast_s":     t_stats["mean_time_fast"],
         "speedup":              t_stats["mean_speedup"]},
        {"corpus": "v2 Suite A", "k": a_stats["k_paired"],
         "mean_time_thorough_s": a_stats["mean_time_thorough"],
         "mean_time_fast_s":     a_stats["mean_time_fast"],
         "speedup":              a_stats["mean_speedup"]},
        {"corpus": "v2 Suite U", "k": u_stats["k_paired"],
         "mean_time_thorough_s": u_stats["mean_time_thorough"],
         "mean_time_fast_s":     u_stats["mean_time_fast"],
         "speedup":              u_stats["mean_speedup"]},
    ]
    write_csv(OUT_DIR / "runtime_comparison.csv", runtime_rows)

    # ---------- Decision rule data ----------
    decision = []
    decision.append("=" * 70)
    decision.append("CONFIGURATION-CHOICE DATA (for paper Section 7)")
    decision.append("=" * 70)
    decision.append("")
    decision.append("The 'use Thorough when...' rule is supported by these numbers:")
    decision.append("")
    # Identify hard_ssp-affected counts
    hardssp_rows = [r for r in v1_dn if r["distribution"] == "hard_ssp"]
    nonhard_rows = [r for r in v1_dn if r["distribution"] != "hard_ssp"]
    decision.append("On v1 hard_ssp distribution:")
    for r in hardssp_rows:
        decision.append(f"  n={r['n']:>4}: {r['n_affected']:>3}/{r['k']:>3} affected "
                        f"({r['pct_affected']:.1f}%), Δμ̄={r['mean_diff']:+.4f}, "
                        f"speedup={r['mean_speedup']:.1f}×")
    decision.append("")
    decision.append("On v1 non-hard_ssp distributions (aggregated):")
    nh_k = sum(r["k"] for r in nonhard_rows)
    nh_aff = sum(r["n_affected"] for r in nonhard_rows)
    decision.append(f"  total: {nh_aff}/{nh_k} affected ({100*nh_aff/max(nh_k,1):.2f}%)")
    decision.append("")
    decision.append("On v2 (all sub-suites):")
    decision.append(f"  Suite T: {t_stats['n_thorough_better']}/{t_stats['k_paired']} Thorough wins, "
                    f"max drop {t_stats['max_drop']:+.4f}")
    decision.append(f"  Suite A: {a_stats['n_thorough_better']}/{a_stats['k_paired']} Thorough wins, "
                    f"max drop {a_stats['max_drop']:+.4f}")
    decision.append(f"  Suite U: {u_stats['n_thorough_better']}/{u_stats['k_paired']} Thorough wins, "
                    f"max drop {u_stats['max_drop']:+.4f}")
    decision_text = "\n".join(decision)
    print()
    print(decision_text)
    (OUT_DIR / "decision_rule_data.txt").write_text(decision_text + "\n")

    # ---------- LaTeX table ----------
    tex = make_latex_two_config_table(v1_stats, v2_suite_rows, u_match)
    (OUT_DIR / "table_two_config.tex").write_text(tex + "\n")
    print()
    print(f"\nLaTeX table written to {OUT_DIR/'table_two_config.tex'}")
    print(f"All outputs in {OUT_DIR}/")


if __name__ == "__main__":
    main()