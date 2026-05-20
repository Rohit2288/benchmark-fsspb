# Paper paragraphs — paste into Section 5.X (Benchmark-FSSP-2)

## Suite T: Tight-spread instances

Sub-suite T consists of 122 instances with very tight fuzzy spreads
(Δ ∈ {0.0001, 0.0005}) at large item counts (n ∈ {500, 1000}), designed to
probe whether algorithms can locate the narrow window of solutions that satisfy
a near-crisp target. FH-GA achieves mean μ* = 1.0000
(min = 1.0000) — that is,
perfect performance on every instance. By contrast, the stochastic baselines
each fail on at least one tight-spread instance: vanilla GA achieves mean μ* =
0.9803 with minimum
0.7500, and random
search 0.9861/0.7500.
α-FPTAS averages 0.9907.
The Suite-T result demonstrates that FH-GA's fuzzy-feasibility-biased
crossover (FB-UX) is what allows it to localize the narrow Δ-band reliably
where unguided stochastic search and the crisp α-cut decomposition fall short.

## Suite A: Adversarial distributions

Sub-suite A contains 360 instances drawn from three adversarial
item distributions — near-equal items (where many subsets cluster around T^M),
Avis–Lai high-magnitude items (where the dynamic-programming reach is sparse
and irregular), and density-doubled hard SSP instances (where the standard
hard-SSP construction is packed more tightly). On these instances all
algorithms drop substantially from their Benchmark-FSSP-1 performance: mean
μ* falls to 0.9039 for FH-GA,
0.8830 for vanilla GA,
0.8744 for random search, and
0.8809 for α-FPTAS — confirming the reviewer's
intuition that the original benchmark was insufficiently hard and that the
v2 axes do produce genuinely discriminating workloads.

FH-GA remains the strictly best algorithm on aggregate (mean μ* =
0.9039 vs the strongest baseline VGA at
0.8830, a margin of
+0.0209).
The hardest sub-class is the Avis–Lai construction at small n (50–200) with
tight Δ = 0.01, where FH-GA's per-instance μ* ranges from 0.18 to 0.99
depending on whether the constructed item magnitudes admit a near-T^M subset
at all; all algorithms cluster within ≈10⁻³ of each other on these particular
instances, indicating that the difficulty is intrinsic to the construction
rather than algorithmic.

## Suite U: Unreachable-T^M instances (the failure-mode question)

Sub-suite U directly addresses the reviewer's question of whether reported
FH-GA "failures" on the original benchmark were algorithmic shortcomings or
fundamental properties of the instance. We construct 384 instances
(n ∈ {15, 18, 20, 22}) for which T^M is provably unreachable, i.e., no
subset of items sums to exactly T^M. For each instance the true optimal μ*
is computed by exhaustive enumeration during generation (and stored in the
instance metadata as `true_optimum_mu`).

The headline result is unambiguous: **FH-GA matches the true optimum on
384/384 (100.0%) of Suite-U instances**, with mean
gap (true − FH-GA) = +0.000000 and maximum gap =
+0.000000. When the fuzzy optimum is sub-unity by construction,
FH-GA discovers the exact optimum every time. This is the definitive answer
to whether sub-unity FH-GA outcomes reflect algorithm failures or instance
properties: when the latter occurs, FH-GA correctly identifies the boundary
and reports the true sub-unity value, never overshooting or settling for a
worse achievable subset.

α-FPTAS (the strongest deterministic baseline) achieves mean μ* =
0.7290, vanilla GA 0.6660,
and random search 0.6785, all of which
fall short of FH-GA's 0.7469. The aggregate mean of
0.7469 (well below 1) is itself a property of the
benchmark: by construction, the true optima are sub-unity, and FH-GA's
aggregate score is bounded by them.

