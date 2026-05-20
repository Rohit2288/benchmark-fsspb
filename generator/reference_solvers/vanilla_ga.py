"""VANILLA-GA reference solver."""

from __future__ import annotations
import random
from typing import Dict, List, Optional, Sequence
from algorithm.fuzzy import TriangularFuzzyNumber


def vanilla_ga(items: Sequence[float], target: TriangularFuzzyNumber,
               budget: int = 50_000, pop_size: Optional[int] = None,
               seed: Optional[int] = None) -> Dict:
    n = len(items)
    rng = random.Random(seed)
    N = pop_size if pop_size is not None else max(50, 2 * n)
    p_c = 0.9
    p_m = 1.0 / n

    def eval_chrom(chrom):
        s = sum(a for a, b in zip(items, chrom) if b == 1)
        return target.mu(s)

    pop: List[List[int]] = []
    fitnesses: List[float] = []
    density = min(1.0, target.T_M / max(sum(items), 1e-9))
    for _ in range(N):
        chrom = [1 if rng.random() < density else 0 for _ in range(n)]
        pop.append(chrom)
        fitnesses.append(eval_chrom(chrom))
    fes = N
    best_idx = max(range(N), key=lambda i: fitnesses[i])
    best_chrom = list(pop[best_idx])
    best_mu = fitnesses[best_idx]

    def tournament():
        cands = rng.sample(range(N), 3)
        return max(cands, key=lambda i: fitnesses[i])

    while fes < budget:
        new_pop = []
        new_fit = []
        elite_idx = max(range(N), key=lambda i: fitnesses[i])
        new_pop.append(list(pop[elite_idx]))
        new_fit.append(fitnesses[elite_idx])
        while len(new_pop) < N and fes < budget:
            i1 = tournament(); i2 = tournament()
            p1, p2 = pop[i1], pop[i2]
            if rng.random() < p_c:
                c1 = [a if rng.random() < 0.5 else b for a, b in zip(p1, p2)]
                c2 = [a if rng.random() < 0.5 else b for a, b in zip(p2, p1)]
            else:
                c1 = list(p1); c2 = list(p2)
            for c in (c1, c2):
                for k in range(n):
                    if rng.random() < p_m:
                        c[k] = 1 - c[k]
            for c in (c1, c2):
                if len(new_pop) >= N or fes >= budget: break
                new_pop.append(c)
                f = eval_chrom(c)
                new_fit.append(f)
                fes += 1
                if f > best_mu:
                    best_mu = f
                    best_chrom = list(c)
        pop = new_pop
        fitnesses = new_fit
        if best_mu >= 1.0 - 1e-9: break
    best_sum = sum(a for a, b in zip(items, best_chrom) if b == 1)
    return {"mu": best_mu, "sum": best_sum, "chromosome": best_chrom,
            "fitness_evals": fes, "solver": "vanilla_ga"}