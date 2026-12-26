# Bernoulli estimation

Run from the repository root with Python and NumPy. The first command checks the deterministic calculations offline without writing files. The second adds Monte Carlo checks and writes fresh CSVs. The third verifies the four public cohort counts online.

```sh
python estimation/estimate.py
python estimation/estimate.py --simulate --output outputs/estimation
python estimation/estimate.py --verify-uci
```

The reference files are in [results](results). The simulation uses NumPy's seeded generator for reproducible research. Never use these seeds to protect confidential records.

## Using a new design

Provide positive integer center sizes and a matching budget vector, or a common scalar budget. The independent releases are center means with Laplace scales $1/(n_i\varepsilon_i)$. Public weights combine their values. The following example calculates worst-case MSE for a common Bernoulli mean.

```python
from estimation.estimate import pooled, raw_mse, weights

n, eps = [40, 80, 120], [0.5, 0.2, 0.1]
w = weights(n, eps)["inverse_variance"]
print(w, raw_mse(n, eps, w))
joint_w, scale, joint_mse = pooled(n, eps)
print(joint_w, scale, joint_mse)
```

The inverse-variance rule uses the worst-case Bernoulli variance $1/4$, specializing [Ferrando, Gillenwater and Kulesza (2021)](https://openreview.net/pdf?id=CbArlTV4tr). The other rules use scores proportional to $n_i$, one, $\min(n_i,n_i^2\varepsilon_i^2)$ or $\min(n_i,n_i^2\varepsilon_i^2/8)$. The last rule has a sharp worst-case MSE ratio of $9/8$ relative to inverse variance, before projection. For two centers of size one with $\varepsilon_1^2=8$ and $\varepsilon_2^2\to\infty$, both scaled scores equal one. Their equal-weight risk tends to $3/16$ and the optimum tends to $1/6$. The script checks convergence along four finite designs.

## One jointly privatized weighted mean

[pooled.csv](results/pooled.csv) compares the same and opposite orderings of sizes and budgets in the ten-center design. Joint computation allows a single perturbation of the weighted sum of the original sample means. With fixed weights summing to one, the required Laplace scale is $s=\max_i |w_i|/(n_i\varepsilon_i)$. The objective is $\sum_i w_i^2/(4n_i)+2s^2$. This is the grouped form of [Chaudhuri, Miagkov and Courtade (2025), Eq. (8)](https://doi.org/10.1109/TIT.2024.3511498), with per-record weight $w_i/n_i$.

The solution has $w_i=s n_i\min(b,\varepsilon_i)$, where $s$ normalizes the weights and $\sum_i n_i\varepsilon_i(b-\varepsilon_i)_+=8$. Sorting the budgets and evaluating the candidate thresholds on prefixes gives the unique threshold in $O(m\log m)$ time. The separate-to-joint MSE ratio is 2.1413 for opposite ordering and 1.0698 for same ordering. The calculation assumes the analyst can obtain this joint private release.

## Projection

[projection.csv](results/projection.csv) reports MSE in squared probability units before and after projecting **the final weighted estimate** onto $[0,1]$. Multiply by 1,000 for tables in those units. The design uses Figure 2(b) at $h=0,0.5,1$. The eight means are 0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4 and 0.5. The other half of the parameter space follows by symmetry. Every rule has its largest projected MSE on this grid at 0.5. At $h=0.5$ the variance-scaled variant has lower MSE than inverse variance through the tested mean 0.1. The ordering reverses from 0.2 onward, including before projection.

For the weighted release $Y$, the projected risk equals $\theta^2+2\int_0^1(x-\theta)P(Y>x)\,dx$. The code inverts the product of the binomial and Laplace characteristic functions and integrates over $x$ analytically. Frequency spacing and cutoff change from $(1,1600)$ to $(0.5,3200)$. The maximum absolute change in MSE is below $3\times10^{-14}$ on these designs. This is an empirical check. Repeat refinement when changing the design. Differences of this size between projected and raw risks can reflect roundoff.

[simulation.csv](results/simulation.csv) reports Monte Carlo MSE, its standard error and the signed difference from numerical inversion in standard errors. The five rules share draws in each design. Seed 20261124 generates two million replicates per combination of $h=0.5,1$ and $\theta=0,0.05,0.5$, in batches of 250,000. At $h=0.5,\theta=0.05$, two discrepancies reach −3.47 and −3.64 standard errors. The file also includes an independent eight-million-draw check of that design with seed 20261217. Its largest absolute discrepancy is 1.07 standard errors.

## UCI Heart Disease

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). [Heart Disease](https://doi.org/10.24432/C52P4X). UCI Machine Learning Repository. The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

[heart_counts.csv](heart_counts.csv) adapts the four processed files from the [UCI archive](https://archive.ics.uci.edu/static/public/45/heart+disease.zip). Each row gives the original archive member, number of records and count of positive labels. A positive label means the last field, `num`, is greater than zero. All 920 labels are observed. Missing values in unrelated fields do not exclude a row. The optional verification reads the archive in memory and checks these aggregates.

[heart.csv](results/heart.csv) fixes all records and uses the pooled empirical fraction $509/920$ as target. Only Laplace noise varies. Bias, standard deviation and RMSE are in percentage points before projection at $\varepsilon=0.1$. For center fractions $p_i$, bias is $\sum_i w_i p_i-509/920$ and noise variance is $2\sum_i(w_i/(n_i\varepsilon))^2$. Sample shares yield RMSE 3.07 points. Common-mean inverse variance yields 5.12 points with bias −4.19 points. One pooled release yields 1.54 points. This example illustrates how changing weights can change the target under heterogeneous prevalences.
