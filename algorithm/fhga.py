"""algorithm/fhga.py — Fuzzy-Hybrid Genetic Algorithm (FH-GA) for FSSP-Opt.

INSTRUMENTED VERSION (v2)

Changes from v1:
1. Adds five new counters tracked through the run and returned in FHGAResult:
   - wbf_repair_count       : how many times the windowed brute-force repair fired
   - wbf_repair_time_s      : cumulative wall-clock seconds spent inside repair
   - apex_crossings         : how many local-search single-flip evaluations
                              crossed the apex T^M (answers reviewer's Q1)
   - ls_invocations         : how many times local search was actually invoked
   - total_time_s           : total wall-clock time for run() itself
2. Renames `_dp_repair` internally to `_wbf_repair` (with `_dp_repair` kept as
   an alias for backward-compatibility, but the trigger logic now lives in the
   correctly-named method).
3. The public Δμ computation continues to use the direct `mu(S±a_i)` form,
   which correctly handles apex crossings (this was already correct in v1;
   v2 just adds a counter so we can REPORT how often crossings occur).

Everything else is byte-identical to v1. Same RNG, same defaults, same
algorithmic behaviour. The new counters are purely observational — they
do NOT change any decision.
"""

from __future__ import annotations
import math
import random
import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from .fuzzy import TriangularFuzzyNumber


@dataclass
class FHGAConfig:
    pop_size: Optional[int] = None
    max_generations: int = 200
    elite: int = 2
    tournament_size: int = 3
    p_c0: float = 0.8
    p_m0: Optional[float] = None
    gamma: float = 0.5
    p_ls: float = 0.3
    p_kick: float = 0.1
    ls_max_iters: int = 20
    init_greedy_frac: float = 0.30
    init_alpha_frac: float = 0.20
    pc_low: float = 0.5
    pc_high: float = 0.95
    pm_low_mult: float = 0.5
    pm_high_mult: float = 5.0
    w_max: int = 12
    eps_stop: float = 1e-3
    G_stag: int = 20
    fitness_change_eps: float = 1e-6
    seed: Optional[int] = None
    verbose: int = 0

    def materialize(self, n: int) -> "FHGAConfig":
        new = FHGAConfig(**self.__dict__)
        if new.pop_size is None:
            new.pop_size = max(50, 4 * n)
        if new.p_m0 is None:
            new.p_m0 = 1.0 / n
        return new


@dataclass
class FHGAResult:
    best_chromosome: List[int]
    best_sum: float
    best_mu: float
    selected_indices: List[int]
    selected_items: List[float]
    generations_run: int
    fitness_evaluations: int
    history_best: List[float] = field(default_factory=list)
    history_mean: List[float] = field(default_factory=list)
    history_diversity: List[float] = field(default_factory=list)
    history_pc: List[float] = field(default_factory=list)
    history_pm: List[float] = field(default_factory=list)
    restarts: int = 0
    # ---- NEW INSTRUMENTATION FIELDS (v2) -----------------------------------
    wbf_repair_count: int = 0          # # of times windowed brute-force repair fired
    wbf_repair_time_s: float = 0.0     # cumulative seconds inside repair
    apex_crossings: int = 0            # # of local-search flip evaluations that crossed T^M
    ls_invocations: int = 0            # # of times _gradient_local_search was entered
    total_time_s: float = 0.0          # total wall-clock for run() itself


class _Individual:
    __slots__ = ("chrom", "S", "f")

    def __init__(self, chrom, S, f):
        self.chrom = chrom
        self.S = S
        self.f = f

    def clone(self):
        return _Individual(list(self.chrom), self.S, self.f)


class FuzzyHybridGA:
    def __init__(self, items, target, config=None):
        if not items:
            raise ValueError("items must be non-empty")
        if any(a <= 0 for a in items):
            raise ValueError("items must be strictly positive")
        self.items = list(items)
        self.n = len(self.items)
        self.target = target
        self.cfg = (config or FHGAConfig()).materialize(self.n)
        self.rng = random.Random(self.cfg.seed)
        min_spread = max(min(self.target.delta_L, self.target.delta_R), 1e-9)
        self.rho = [a / min_spread for a in self.items]
        self.rho_max = max(self.rho) if self.rho else 1.0
        self._fe_count = 0
        self._p_c = self.cfg.p_c0
        assert self.cfg.p_m0 is not None
        self._p_m = self.cfg.p_m0
        # ---- NEW INSTRUMENTATION COUNTERS (v2) -----------------------------
        self._wbf_repair_count: int = 0
        self._wbf_repair_time_s: float = 0.0
        self._apex_crossings: int = 0
        self._ls_invocations: int = 0

    def run(self):
        cfg = self.cfg
        t_run_start = time.perf_counter()
        population = self._hybrid_init()
        best_ever = max(population, key=lambda ind: ind.f).clone()
        hist_best, hist_mean, hist_div = [], [], []
        hist_pc, hist_pm = [], []
        stagnation = 0
        prev_best_f = best_ever.f
        restarts = 0
        gens_run = 0
        for t in range(1, cfg.max_generations + 1):
            gens_run = t
            Q = []
            while len(Q) < cfg.pop_size:
                p1 = self._tournament(population)
                p2 = self._tournament(population)
                c1, c2 = self._fb_uniform_crossover(p1, p2)
                self._impact_mutate(c1, t, cfg.max_generations)
                self._impact_mutate(c2, t, cfg.max_generations)
                Q.append(c1)
                if len(Q) < cfg.pop_size:
                    Q.append(c2)
            for ind in Q:
                if self.rng.random() < cfg.p_ls:
                    self._gradient_local_search(ind)
            for ind in Q:
                if ind.f == 0.0:
                    self._wbf_repair(ind)
            population = self._elitist_replace(population, Q)
            gen_best = max(population, key=lambda ind: ind.f)
            if gen_best.f > best_ever.f:
                best_ever = gen_best.clone()
            diversity = self._diversity(population)
            mean_f = sum(ind.f for ind in population) / len(population)
            hist_best.append(best_ever.f)
            hist_mean.append(mean_f)
            hist_div.append(diversity)
            hist_pc.append(self._p_c)
            hist_pm.append(self._p_m)
            self._fuzzy_controller(diversity, best_ever.f)
            if cfg.verbose:
                print(f"[gen {t:3d}] mu*={best_ever.f:.4f} mean={mean_f:.4f} div={diversity:.3f}")
            if best_ever.f >= 1.0 - cfg.eps_stop:
                break
            if best_ever.f - prev_best_f < cfg.fitness_change_eps:
                stagnation += 1
            else:
                stagnation = 0
            prev_best_f = best_ever.f
            if stagnation > cfg.G_stag:
                population = self._restart(population, best_ever)
                stagnation = 0
                restarts += 1
        total_time_s = time.perf_counter() - t_run_start
        selected = [i for i, b in enumerate(best_ever.chrom) if b == 1]
        return FHGAResult(
            best_chromosome=best_ever.chrom,
            best_sum=best_ever.S,
            best_mu=best_ever.f,
            selected_indices=selected,
            selected_items=[self.items[i] for i in selected],
            generations_run=gens_run,
            fitness_evaluations=self._fe_count,
            history_best=hist_best, history_mean=hist_mean,
            history_diversity=hist_div, history_pc=hist_pc,
            history_pm=hist_pm, restarts=restarts,
            # ---- NEW INSTRUMENTATION FIELDS (v2) -----------------------------
            wbf_repair_count=self._wbf_repair_count,
            wbf_repair_time_s=self._wbf_repair_time_s,
            apex_crossings=self._apex_crossings,
            ls_invocations=self._ls_invocations,
            total_time_s=total_time_s,
        )

    def _hybrid_init(self):
        cfg = self.cfg
        N = cfg.pop_size
        N_g = int(cfg.init_greedy_frac * N)
        N_a = int(cfg.init_alpha_frac * N)
        N_r = N - N_g - N_a
        P = []
        for _ in range(N_g):
            jitter = self.rng.gauss(0.0, 0.05) * self.target.T_M
            tau = max(self.target.T_L,
                      min(self.target.T_R, self.target.T_M + jitter))
            chrom = self._greedy_fill(tau)
            P.append(self._evaluate(chrom))
        for _ in range(N_a):
            alpha = self.rng.uniform(0.2, 0.9)
            L_a, R_a = self.target.alpha_cut(alpha)
            chrom = self._iss_greedy(L_a, R_a)
            P.append(self._evaluate(chrom))
        total = sum(self.items)
        density = min(1.0, self.target.T_M / max(total, 1e-9))
        for _ in range(N_r):
            chrom = [1 if self.rng.random() < density else 0 for _ in range(self.n)]
            P.append(self._evaluate(chrom))
        return P

    def _greedy_fill(self, tau):
        center = tau / self.n if self.n > 0 else 0.0
        order = sorted(range(self.n), key=lambda i: abs(self.items[i] - center))
        chrom = [0] * self.n
        s = 0.0
        for i in order:
            if s + self.items[i] <= self.target.T_R:
                chrom[i] = 1
                s += self.items[i]
            if s >= tau and self.rng.random() < 0.5:
                break
        return chrom

    def _iss_greedy(self, L, R):
        order = sorted(range(self.n), key=lambda i: self.items[i], reverse=True)
        chrom = [0] * self.n
        s = 0.0
        for i in order:
            if s + self.items[i] <= R:
                chrom[i] = 1
                s += self.items[i]
            if s >= L and self.rng.random() < 0.3:
                break
        return chrom

    def _evaluate(self, chrom):
        S = sum(a for a, x in zip(self.items, chrom) if x == 1)
        f = self.target.mu(S)
        self._fe_count += 1
        return _Individual(chrom, S, f)

    def _reeval_after_flip(self, ind, i):
        if ind.chrom[i] == 1:
            ind.S += self.items[i]
        else:
            ind.S -= self.items[i]
        ind.f = self.target.mu(ind.S)
        self._fe_count += 1

    def _tournament(self, P):
        k = self.cfg.tournament_size
        contenders = self.rng.sample(P, min(k, len(P)))
        return max(contenders, key=lambda ind: ind.f)

    def _fb_uniform_crossover(self, p1, p2):
        if self.rng.random() > self._p_c:
            return p1.clone(), p2.clone()
        w = p1.f / (p1.f + p2.f + 1e-6)
        c1 = [0] * self.n
        c2 = [0] * self.n
        for i in range(self.n):
            if self.rng.random() < w:
                c1[i] = p1.chrom[i]; c2[i] = p2.chrom[i]
            else:
                c1[i] = p2.chrom[i]; c2[i] = p1.chrom[i]
        return self._evaluate(c1), self._evaluate(c2)

    def _impact_mutate(self, ind, t, G_max):
        phi = t / max(G_max, 1)
        pm = self._p_m
        gamma = self.cfg.gamma
        rho_max = self.rho_max if self.rho_max > 0 else 1.0
        for i in range(self.n):
            rho_norm = self.rho[i] / rho_max
            beta = (1.0 - phi) * rho_norm + phi * (1.0 - rho_norm)
            q = pm * (1.0 + gamma * (beta - 0.5))
            q = max(0.0, min(2.0 * pm, q))
            if self.rng.random() < q:
                ind.chrom[i] = 1 - ind.chrom[i]
                self._reeval_after_flip(ind, i)

    def _gradient_local_search(self, ind):
        """
        Lamarckian local search. v2 adds an apex-crossings counter.

        A bit flip "crosses the apex" if Sigma and (Sigma ± a_i) lie on
        opposite sides of T^M. The code's direct mu(Sigma±a_i) evaluation
        handles this correctly regardless; the counter is purely diagnostic
        and supports the paper's discussion of Equation 8.
        """
        cfg = self.cfg
        self._ls_invocations += 1
        T_M = self.target.T_M
        for _ in range(cfg.ls_max_iters):
            improved = False
            best_gain = 0.0
            best_i = -1
            for i in range(self.n):
                sign = 1 if ind.chrom[i] == 0 else -1
                new_S = ind.S + sign * self.items[i]
                new_f = self.target.mu(new_S)
                gain = new_f - ind.f
                # --- Apex-crossing detection (v2 instrumentation) -----------
                # Crossing means Sigma is on one side of T^M and new_S is on
                # the other. Boundary case (Sigma == T^M or new_S == T^M)
                # is not counted as a crossing.
                if (ind.S < T_M and new_S > T_M) or (ind.S > T_M and new_S < T_M):
                    self._apex_crossings += 1
                # ------------------------------------------------------------
                if gain > best_gain + 1e-12:
                    best_gain = gain
                    best_i = i
                self._fe_count += 1
            if best_i >= 0:
                ind.chrom[best_i] = 1 - ind.chrom[best_i]
                self._reeval_after_flip(ind, best_i)
                continue
            ones = [i for i, b in enumerate(ind.chrom) if b == 1]
            zeros = [i for i, b in enumerate(ind.chrom) if b == 0]
            best_gain = 0.0
            best_pair = (-1, -1)
            K = min(20, self.n)
            ones_sorted = sorted(ones, key=lambda i: self.items[i])[:K]
            zeros_sorted = sorted(zeros, key=lambda j: self.items[j])[:K]
            for i in ones_sorted:
                for j in zeros_sorted:
                    new_S = ind.S - self.items[i] + self.items[j]
                    new_f = self.target.mu(new_S)
                    self._fe_count += 1
                    if new_f - ind.f > best_gain + 1e-12:
                        best_gain = new_f - ind.f
                        best_pair = (i, j)
            if best_pair[0] >= 0:
                i, j = best_pair
                ind.chrom[i] = 0
                ind.chrom[j] = 1
                ind.S = ind.S - self.items[i] + self.items[j]
                ind.f = self.target.mu(ind.S)
                self._fe_count += 1
                continue
            if self.rng.random() < cfg.p_kick:
                i = self.rng.randint(0, self.n - 1)
                j = self.rng.randint(0, self.n - 1)
                if i == j:
                    j = (j + 1) % self.n
                sign_i = 1 if ind.chrom[i] == 0 else -1
                sign_j = 1 if ind.chrom[j] == 0 else -1
                new_S = ind.S + sign_i * self.items[i] + sign_j * self.items[j]
                new_f = self.target.mu(new_S)
                self._fe_count += 1
                if new_f > ind.f + 1e-12:
                    ind.chrom[i] = 1 - ind.chrom[i]
                    ind.chrom[j] = 1 - ind.chrom[j]
                    ind.S = new_S
                    ind.f = new_f
                    continue
            if not improved:
                break

    def _wbf_repair(self, ind):
        """
        Windowed Brute-Force Repair.

        v2 rename: this method was previously called `_dp_repair` in v1.
        The implementation is bit-mask brute-force enumeration over the
        top-w_max highest-impact items, NOT dynamic programming. Renamed
        for honesty (per reviewer comment). Backwards-compatible alias
        `_dp_repair` is preserved below.
        """
        if self.target.T_L <= ind.S <= self.target.T_R:
            return
        t_start = time.perf_counter()
        w = min(self.cfg.w_max, self.n)
        if w == 0:
            return
        self._wbf_repair_count += 1
        window = sorted(range(self.n), key=lambda i: self.rho[i], reverse=True)[:w]
        window_set = set(window)
        fixed_sum = sum(self.items[i] for i in range(self.n)
                        if i not in window_set and ind.chrom[i] == 1)
        window_items = [self.items[i] for i in window]
        best_mu = ind.f
        best_mask = -1
        for mask in range(1 << w):
            s = fixed_sum
            for k in range(w):
                if mask & (1 << k):
                    s += window_items[k]
            mu = self.target.mu(s)
            self._fe_count += 1
            if mu > best_mu + 1e-12:
                best_mu = mu
                best_mask = mask
        if best_mask >= 0:
            for k, idx in enumerate(window):
                ind.chrom[idx] = 1 if (best_mask & (1 << k)) else 0
            ind.S = sum(a for a, b in zip(self.items, ind.chrom) if b == 1)
            ind.f = self.target.mu(ind.S)
            self._fe_count += 1
        self._wbf_repair_time_s += time.perf_counter() - t_start

    # Backwards-compatibility alias. Anything that imported or called
    # _dp_repair (e.g., older notebooks) will still work.
    def _dp_repair(self, ind):
        return self._wbf_repair(ind)

    def _elitist_replace(self, parents, offspring):
        N = self.cfg.pop_size
        elite = self.cfg.elite
        parents_sorted = sorted(parents, key=lambda ind: ind.f, reverse=True)
        offspring_sorted = sorted(offspring, key=lambda ind: ind.f, reverse=True)
        E = [ind.clone() for ind in parents_sorted[:elite]]
        R = offspring_sorted[: max(0, N - elite)]
        return E + [ind.clone() for ind in R]

    def _fuzzy_controller(self, D, mu_star):
        def tri_low(x): return max(0.0, min(1.0, 1.0 - x / 0.5))
        def tri_med(x):
            if x < 0.5: return max(0.0, x / 0.5)
            return max(0.0, 2.0 - x / 0.5)
        def tri_high(x): return max(0.0, min(1.0, (x - 0.5) / 0.5))
        D_low, D_med, D_high = tri_low(D), tri_med(D), tri_high(D)
        f_low, f_med, f_high = tri_low(mu_star), tri_med(mu_star), tri_high(mu_star)
        pc_strengths = {"LOW": 0.0, "MED": 0.0, "HIGH": 0.0}
        pm_strengths = {"LOW": 0.0, "MED": 0.0, "HIGH": 0.0}
        def fire(d, fterm, pc_label, pm_label):
            alpha = min(d, fterm)
            if alpha > pc_strengths[pc_label]:
                pc_strengths[pc_label] = alpha
            if alpha > pm_strengths[pm_label]:
                pm_strengths[pm_label] = alpha
        fire(D_low, f_low, "MED", "HIGH")
        fire(D_low, f_med, "LOW", "HIGH")
        fire(D_low, f_high, "LOW", "MED")
        fire(D_med, f_low, "HIGH", "MED")
        fire(D_med, f_med, "MED", "MED")
        fire(D_med, f_high, "MED", "LOW")
        fire(D_high, f_low, "HIGH", "LOW")
        fire(D_high, f_med, "HIGH", "LOW")
        fire(D_high, f_high, "MED", "LOW")
        cfg = self.cfg
        pc_centers = {"LOW": cfg.pc_low, "MED": 0.5 * (cfg.pc_low + cfg.pc_high), "HIGH": cfg.pc_high}
        pm_low_val = cfg.pm_low_mult / self.n
        pm_high_val = cfg.pm_high_mult / self.n
        pm_centers = {"LOW": pm_low_val, "MED": 0.5 * (pm_low_val + pm_high_val), "HIGH": pm_high_val}
        pc_num = sum(pc_strengths[k] * pc_centers[k] for k in pc_strengths)
        pc_den = sum(pc_strengths.values())
        pm_num = sum(pm_strengths[k] * pm_centers[k] for k in pm_strengths)
        pm_den = sum(pm_strengths.values())
        new_pc = pc_num / pc_den if pc_den > 1e-9 else self._p_c
        new_pm = pm_num / pm_den if pm_den > 1e-9 else self._p_m
        self._p_c = 0.6 * self._p_c + 0.4 * new_pc
        self._p_m = 0.6 * self._p_m + 0.4 * new_pm

    def _diversity(self, P):
        N = len(P)
        if N < 2: return 0.0
        n_samples = max(10, int(math.sqrt(N)))
        total = 0.0
        for _ in range(n_samples):
            i, j = self.rng.sample(range(N), 2)
            xi, xj = P[i].chrom, P[j].chrom
            dH = sum(1 for a, b in zip(xi, xj) if a != b)
            total += dH / self.n
        return total / n_samples

    def _restart(self, population, best_ever):
        sorted_pop = sorted(population, key=lambda ind: ind.f, reverse=True)
        keep = [sorted_pop[0].clone(),
                sorted_pop[1].clone() if len(sorted_pop) > 1 else sorted_pop[0].clone()]
        fresh = self._hybrid_init()
        new_pop = keep + fresh
        new_pop = new_pop[: self.cfg.pop_size]
        self._p_c = self.cfg.p_c0
        self._p_m = self.cfg.p_m0
        return new_pop