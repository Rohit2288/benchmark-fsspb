"""Difficulty calibration."""

from __future__ import annotations
import statistics
from typing import Any, Dict, List, Sequence

from algorithm.fuzzy import TriangularFuzzyNumber
from generator.reference_solvers import (
    alpha_cut_fptas, dp_exact, greedy_center, random_search, vanilla_ga,
)


def categorize(scores):
    g = scores.get("greedy_mu", 0.0)
    v = scores.get("vanilla_ga_median_mu", 0.0)
    if g >= 0.95: return "easy"
    if v >= 0.95: return "medium"
    if v >= 0.80: return "hard"
    return "very_hard"


def calibrate(items, target, vanilla_ga_seeds=5, vanilla_ga_budget=50_000,
              random_search_budget=10_000, alpha_eps=0.01,
              dp_exact_max_n=50, dp_exact_max_TR=10_000_000) -> Dict[str, Any]:
    scores: Dict[str, Any] = {}
    scores["greedy_mu"] = greedy_center(items, target)["mu"]
    scores["random_search_mu"] = random_search(items, target,
                                                budget=random_search_budget, seed=0)["mu"]
    vga_mus = []
    for s in range(vanilla_ga_seeds):
        r = vanilla_ga(items, target, budget=vanilla_ga_budget, seed=s)
        vga_mus.append(r["mu"])
    scores["vanilla_ga_median_mu"] = statistics.median(vga_mus)
    scores["vanilla_ga_max_mu"] = max(vga_mus)
    n = len(items)
    if n <= dp_exact_max_n and target.T_R <= dp_exact_max_TR:
        dp = dp_exact(items, target, max_TR=dp_exact_max_TR)
        if dp.get("feasible"):
            scores["dp_exact_mu"] = dp["mu"]
            scores["optimum_known"] = True
    if "dp_exact_mu" not in scores:
        ac = alpha_cut_fptas(items, target, eps=alpha_eps)
        scores["alpha_fptas_mu"] = ac["mu"]
        scores["optimum_known"] = False
    scores["category"] = categorize(scores)
    return scores