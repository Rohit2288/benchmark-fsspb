# benchmark-fsspb

**Reproducibility artifact for** *A Fuzzy-Hybrid Genetic Algorithm for the Fuzzy
Subset Sum Problem* (Rohit Sharma, submitted to Genetic Programming and
Evolvable Machines, 2026).

This repository contains the FH-GA algorithm in two operating configurations
(Fast and Thorough), a 3,118-instance benchmark suite (Benchmark-FSSP-1), a
866-instance discriminating benchmark suite (Benchmark-FSSP-2), the four
reference baselines (Greedy, RandSearch, VanillaGA, α-cut FPTAS), all the
experiment drivers and analysis scripts, and frozen result CSVs.

## Headline empirical claims

| Claim | Source |
|---|---|
| FH-GA-Thorough matches the brute-force-verified true optimum on 384/384 (100%) Suite U instances | `results/experiment_v2_U.csv` |
| FH-GA-Fast matches on 381/384 (99.2%) at 5–150× speedup | `results/experiment_v2_U_no_wbf.csv` |
| α-cut FPTAS overshoots true optimum on 164/384 (42.7%) of Suite U instances | `results/experiment_v2_U.csv` |
| Both configurations achieve μ\* = 1.0000 on all 122 Suite T tight-spread instances | `results/experiment_v2_T*.csv` |

Reproducing these claims end-to-end requires Python ≥ 3.11 and is documented below.

## Repository structure

```
benchmark-fsspb/
├── algorithm/                    # FH-GA algorithm
│   ├── fhga.py                   # The main algorithm (instrumented v2)
│   └── fuzzy.py                  # Triangular fuzzy numbers + Mamdani controller helpers
├── generator/                    # Instance generators + reference solvers
│   ├── generate.py               # v1 generator (Benchmark-FSSP-1)
│   ├── generate_v2.py            # v2 generator (Benchmark-FSSP-2; 3 sub-suites)
│   ├── distributions.py          # v1 distributions (uniform, geometric, bimodal, …)
│   ├── distributions_v2.py       # v2 distributions (near_equal, avis_lai, density_doubled_hard_ssp)
│   ├── witness.py                # Witness sampling and target construction
│   └── reference_solvers/        # The four baseline algorithms
│       ├── greedy_center.py      # Greedy center-of-mass heuristic
│       ├── random_search.py      # Random search baseline
│       ├── vanilla_ga.py         # Vanilla genetic algorithm baseline
│       └── alpha_cut_fptas.py    # α-cut FPTAS baseline
├── experiments/                  # Experiment drivers and analyzers
│   ├── parallel_experiments.py   # v1 experiment driver
│   ├── run_v2_experiments.py     # v2 experiment driver
│   ├── run_no_wbf_overnight.py   # Configuration-comparison driver
│   ├── analyze_v2_results.py     # v2 corpus analyzer
│   ├── analyze_two_configurations.py  # Fast vs Thorough comparison
│   └── diagnose_wbf_dependents.py     # Where does WBF-Repair earn its keep?
├── instances_out/                # Benchmark-FSSP-1 instances (3,118 JSON files)
│   └── instances/                # v1 corpus, organized by distribution/n
├── instances_out_v2/             # Benchmark-FSSP-2 instances (866 JSON files)
│   ├── instances/
│   │   ├── suite_T/              # 122 tight-spread instances
│   │   ├── suite_A/              # 360 adversarial-distribution instances
│   │   └── suite_U/              # 384 unreachable-T_M instances (with true optima)
│   └── MANIFEST.sha256           # Checksums of all 866 v2 files
├── results/                      # Frozen experimental results (CSVs)
├── requirements.txt
├── CITATION.cff
├── LICENSE                       # MIT
└── README.md
```

Figures are not shipped in this release; they are reproducible from the
result CSVs in `results/` via the analysis scripts in `experiments/`.

## Quickstart

```bash
# 1. Clone and install
git clone https://github.com/Rohit2288/benchmark-fsspb.git
cd benchmark-fsspb
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Verify instance integrity (run from the repo root)
sha256sum -c instances_out_v2/MANIFEST.sha256

# 3. (Optional) Regenerate instances from scratch to confirm determinism
#    Both corpora are shipped, so this is only needed to verify the
#    generators reproduce the shipped instances bit-for-bit.
python3 generator/generate.py --out /tmp/regen_v1       # v1: ~30 seconds
python3 generator/generate_v2.py --out /tmp/regen_v2    # v2: ~25 seconds

# 4. Run a smoke test: FH-GA-Thorough on one instance
python3 -c "
from algorithm.fhga import FuzzyHybridGA, FHGAConfig
from algorithm.fuzzy import TriangularFuzzyNumber
import json
inst = json.load(open('instances_out_v2/instances/suite_T/uniform/n500/'
                      'fsspb2-T-uniform-n500-d0005-sym-s00.json'))
target = TriangularFuzzyNumber(**inst['target'])
solver = FuzzyHybridGA(inst['items'], target, FHGAConfig(seed=0))
result = solver.run()
print(f'mu* = {result.best_mu:.4f}  (expected: 1.0000)')
print(f'WBF-Repair invocations: {result.wbf_repair_count}')
"
```

## Reproducing the paper's results

```bash
# v1 corpus (3,118 instances × 3 seeds, ≈ 1–2 hours on 7-worker laptop)
python3 experiments/parallel_experiments.py

# v2 corpus (866 instances × 3 seeds, ≈ 20–30 minutes on 7-worker laptop)
python3 experiments/run_v2_experiments.py

# Configuration comparison (Fast vs Thorough across all corpora, ≈ 1 hour)
python3 experiments/run_no_wbf_overnight.py

# Analysis (≈ 5 seconds)
python3 experiments/analyze_v2_results.py
python3 experiments/analyze_two_configurations.py
```

Outputs are written to `results/` as CSV files. The shipped `results/` already
contains the reference CSVs produced for the paper; re-running the drivers
will overwrite these.

## Two FH-GA configurations

FH-GA is presented in two operating configurations sharing identical core
mechanisms (hybrid initialization, fitness-biased uniform crossover,
impact-aware mutation, gradient-guided local search, Mamdani fuzzy
controller, elitism + restart):

- **FH-GA-Fast** — the 5 core mechanisms. Default for general workloads.
- **FH-GA-Thorough** — Fast + an optional Windowed Brute-Force Repair
  mechanism. Recommended for correctness-critical applications and
  adversarial small-n workloads (`hard_ssp` family).

```python
# FH-GA-Fast (no WBF-Repair)
from algorithm.fhga import FuzzyHybridGA
FuzzyHybridGA._wbf_repair = lambda self, ind: None   # disable WBF
solver = FuzzyHybridGA(items, target, cfg)

# FH-GA-Thorough (default; WBF-Repair enabled)
solver = FuzzyHybridGA(items, target, cfg)
```

The paper's Section 7 includes a precise "configuration choice" rule.

## Benchmark-FSSP-2 sub-suites

| Sub-suite | k | Probes | True optima |
|---|---|---|---|
| Suite T (tight-spread) | 122 | Δ ∈ {0.0001, 0.0005} at n ∈ {500, 1000} | Achievable (μ\*=1) |
| Suite A (adversarial) | 360 | near_equal, avis_lai, density_doubled_hard_ssp at n ∈ {50,100,200,500} | Mostly achievable |
| Suite U (unreachable T_M) | 384 | n ∈ {15, 18, 20, 22} with T_M deliberately unreachable | Sub-unity, computed by exhaustive enumeration |

Each instance carries machine-readable metadata under
`metadata.construction.v2_axes`, including (for Suite U) the brute-force
`true_optimum_mu` and the `nearest_reachable_gap`.

## Citation

If you use this software or benchmark, please cite both the paper and the
archived artifact.

**Paper:**

```bibtex
@article{sharma2026fhga,
  author  = {Sharma, Rohit},
  title   = {A Fuzzy-Hybrid Genetic Algorithm for the Fuzzy Subset Sum Problem},
  journal = {Genetic Programming and Evolvable Machines},
  year    = {2026},
  note    = {Manuscript submitted for publication.}
}
```

**Artifact (this repository, archived on Zenodo):**

```bibtex
@software{sharma2026fhga_artifact,
  author    = {Sharma, Rohit},
  title     = {benchmark-fsspb: FH-GA and a discriminating benchmark
               suite for the Fuzzy Subset Sum Problem},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.20312050},
  url       = {https://doi.org/10.5281/zenodo.20312050}
}
```

The DOI `10.5281/zenodo.20312050` is the *concept DOI* — it always
resolves to the latest archived version. A machine-readable citation is
provided in `CITATION.cff`. When the paper is accepted, this README and
`CITATION.cff` will be updated with the publication DOI.

## Integrity and reproducibility notes

- All instance JSONs carry a `checksum_sha256` field validating the
  canonical payload. The v2 corpus also has an aggregate
  `instances_out_v2/MANIFEST.sha256`.
- The FH-GA RNG is seeded via the `seed` field of `FHGAConfig`; same
  seed → same trajectory.
- The v2 generator hashes `(suite, n, distribution, delta, asymmetry, seed)`
  into the numpy PCG64 seed, so regeneration is bitwise-deterministic.
- All experiments in the paper used Python 3.11.

## License

MIT — see `LICENSE`. You are free to use, modify, and redistribute this
work for academic and commercial purposes, including in your own
benchmarks and papers, with attribution.

## Contact

Rohit Sharma — see GitHub profile for current contact.
ORCID: 0009-0001-8118-7959
