# Additional Gaussian location experiments

Run from the repository root with the same Python dependencies as the main experiments.

```sh
python extensions/check.py
python extensions/thresholds.py
python extensions/power.py
python extensions/benchmark.py
```

The short check verifies a density derivative by finite differences, tests calibration, recomputes two powers and checks the saved tables. The two experiment scripts overwrite their own CSV files in [results](results). To run a single comparison, give its file stem, for example `python extensions/power.py large`. The benchmark prints new measurements without replacing the original timings.

## Reading the results

All tests use significance level 0.05. The symmetric hypotheses have means −0.1 and 0.1, with unit variance. Each center clips observations at its own threshold before summing and adding noise. The LRT, raw sum and clipped sum use the same releases. The clipped sum additionally clips each release to its noiseless range. Power columns are probabilities. Columns ending in `_pp` are differences in percentage points.

| File | Experiment |
| --- | --- |
| [thresholds.csv](results/thresholds.csv) | The 15 balanced designs with 200 observations. All four power columns use the LRT. The threshold choices maximize local linear efficacy, fix k = 0.25, numerically maximize release Fisher information, or numerically maximize finite-sample LRT power, respectively. The three information columns sum over centers. |
| [sign.csv](results/sign.csv) | Per-center linear efficacy of the sign contribution relative to optimal clipping with known variance, computed as (2/π)/(1 + 8/q) divided by ρ(q). |
| [large.csv](results/large.csv) | Hold N = 1024 and q = 1 fixed as n changes, so ε = 1/√n. The LRT gains 0.27, 3.51 and 8.00 points over the clipped sum. |
| [heterogeneous.csv](results/heterogeneous.csv) | Five centers of each type. The size path uses 20 ± x observations at ε = 0.5. The budget path assigns 0.5 × 2^x and 0.5 × 2^(−x) in both orders to centers of sizes 32 and 8. The two paths and assignments share some designs. |
| [one_sided.csv](results/one_sided.csv) | Hold N = 200 and ε = 0.5 fixed. Center contributions at the null mean zero. Compare an LRT designed for 0.2 with an oracle LRT designed for each true positive effect, and with both sums. |
| [gaussian.csv](results/gaussian.csv) | Match the variance of Laplace noise at ε = 0.5 by using Gaussian noise with zCDP budget 0.0625. This comparison holds variance fixed across different privacy definitions. |
| [counterexample.csv](results/counterexample.csv) | Integrate the density of a Gaussian observation clipped to [−1,1] plus independent standard Gaussian noise, including both endpoint masses. Means are ±0.5. The two likelihood ratios differ even though both outputs clip to 1. |
| [simulation.csv](results/simulation.csv) | Continuous draws under each hypothesis for 16 centers of size 64 (100,000 per hypothesis) and five centers each of sizes 38 and 2 (200,000 per hypothesis). Each row includes its seed and binomial Monte Carlo standard error. |
| [reference_timings.json](results/reference_timings.json) | Historical medians in milliseconds on one Intel Xeon 2.10 GHz CPU thread. Timings vary by machine. |

## Numerical details

[dp_engine.py](dp_engine.py) provides an independent check on the main numerical routines. In normalized units each observation contributes clip(X/k, −1, 1). The calculation places the two clipping atoms at the endpoints and splits the Gaussian mass in each interior cell between its adjacent nodes to preserve its first moment. FFT convolution gives the law of the sum and, when needed, its derivative with respect to the mean at fixed k.

The Laplace calculation uses exponential recursions on the grid, with analytic tail masses for the LRT and clipped sum. The raw sum expands each tail over 45 noise scales using midpoint cells. Gaussian convolution extends the grid by 12 noise standard deviations on each side. To keep FFT roundoff in extreme Gaussian tails from setting the entire log likelihood ratio grid, the code determines its range using both densities above 10⁻¹⁵ and cumulative tail tolerance 10⁻¹⁰. Values outside this numerical range go to the extreme bins.

The calculation rounds log likelihood ratios to a common lattice, convolves across centers and randomizes at the boundary to attain the chosen significance level on the lattice. Linear statistics use interpolation onto a common grid. The continuous simulations use the corresponding within-bin cutoffs and interpolate the likelihood ratios on the release grid. Monte Carlo standard errors exclude discretization error.

By default there are 1024 contribution intervals and 16,384 log likelihood ratio intervals across the widest single-center range. The large design with n = 64 uses 512 contribution intervals. The Gaussian comparison uses 32,768 log likelihood ratio intervals. For threshold selection, the search starts with 24 log-spaced points from k*/4 to max(8k*, 3), refines the best bracket by bounded scalar optimization and evaluates the selected thresholds on grids of 2048 and 32,768 intervals. The objective can be very flat. For m = 50 and ε = 0.5, both k ≈ 0.1915 from finite-sample tuning and k ≈ 0.1921 from Fisher information give power 0.222054 to six decimals. Across all 15 designs the linear threshold retains at least 99.5% of the numerically maximized information. The information ordering at k* and k = 0.25 agrees with the finite-sample power ordering in these designs.

The timing comparison uses [the main kernels](../code/backend/numerics.py) for both tests on grids of 2048 and 32,768 intervals. Each measurement includes building the release law, obtaining both hypothesis distributions by symmetry, calibration and power evaluation. Data access and threshold selection are excluded. After one warm-up per test, 24 paired runs alternate which test runs first. The benchmark sets numerical libraries to one thread before import.
