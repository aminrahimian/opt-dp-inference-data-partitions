# Optimizing Differentially Private Inference for Heterogeneous Data Partitions

Python code and reference results for testing Gaussian location hypotheses and estimating a Bernoulli mean from independently privatized center summaries.

- [Use the estimators and likelihood-ratio test](inference.py) with your own public design.
- [Compare Gaussian tests](extensions/README.md) across clipping thresholds, budgets, effect sizes and noise distributions.
- [Study Bernoulli estimators](estimation/README.md) with projection, joint privatization and four public cohorts.

## Start here

Use Python 3.12 or 3.13 in a fresh virtual environment. From the repository root, run `python -m venv .venv`, then activate with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in PowerShell.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python inference.py
```

The example uses five centers of size 32 with budget 1 and five of size 8 with budget 0.25. At level 0.05, its grid-calibrated power is approximately 0.642301. The decision and mean estimate illustrate single draws. The direct dependencies are pinned because different NumPy versions can change seeded binomial draws. No GPU or TeX installation is needed.

### Try another design

```python
import numpy as np
from inference import calibrate_lrt, gaussian_release

n, eps = [20] * 10, [0.5] * 10
test = calibrate_lrt(n, eps, delta=0.2, alpha=0.05)
print(test.size, test.power)  # approximately 0.05, 0.4396
rng = np.random.default_rng(1729)
t = [gaussian_release(rng.normal(0.1, 1, ni), ei, test.delta, rng)
     for ni, ei in zip(n, eps)]
print(test.reject(t, rng))
```

The null and alternative means are $-\Delta/2$ and $+\Delta/2$, with known unit variance. Each center clips observations to $[-k_i,k_i]$, sums, adds independent Laplace noise of scale $2k_i/\varepsilon_i$ and multiplies by $\Delta$. The threshold maximizes local asymptotic power for linear tests. The likelihood-ratio test uses those same releases and a numerical calibration specific to the design. Keep the order of the centers fixed. Increase `M` and `Q` to test numerical convergence.

For a common Bernoulli mean, use `bernoulli_release(x, epsilon, rng)` once per center, then `combine_means(y, n, eps, project=True)` on the vector of releases. Under unequal prevalences, sample shares target the pooled fraction. Changing weights can change the target. See the [weighting examples](estimation/README.md).

**Privacy assumptions.** Sizes, budgets and tuning inputs are public. Centers hold disjoint records, protect changes to one record at fixed size, follow the protocol and draw their noise independently. Different analyses of the same release are postprocessing. Releasing a fresh statistic from the same records requires privacy accounting. The seeded simulations and floating-point samplers are for research on synthetic or public data. Do not use them to protect confidential records.

## Reproduce the results

| Command | Result |
| --- | --- |
| `python reproduce.py` | Build 12 figure PDFs in `outputs/figures/` and the LaTeX source for Tables 1–8 in `outputs/tables/numerical_tables.tex` from saved numbers. |
| `python reproduce.py --full` | Recompute the model calculations, seeded simulations and additional comparisons, check 40 reference CSV files, then build the displays. Allow several minutes on a CPU. |
| `python extensions/check.py` | Run focused checks on the release density derivative, calibration, power and saved comparisons. |
| `python extensions/benchmark.py` | Measure calibration and power computation locally. Timings depend on hardware and software and are excluded from numerical checks. |
| `python estimation/estimate.py --verify-uci` | Optionally download the public UCI archive in memory and verify the four [aggregate counts](estimation/heart_counts.csv). |

The main figures are `fig1_partition.pdf` (Gaussian testing power and Bernoulli estimation error) and `fig2_weights.pdf` (weighting rules). The ten supplementary figures are `figS1.pdf` through `figS10.pdf`.

Both reproduction commands use a temporary directory, work offline after installation and replace corresponding files only under `outputs/`. The full run also writes `outputs/data/`, `outputs/validation/`, `outputs/extensions/results/` and `outputs/estimation/results/`. The table source uses `booktabs`, `longtable` and cross-references to the paper. Check numerical values rather than PDF bytes because metadata and rendering can vary. Keep Python assertions enabled.

[reproduce.py](reproduce.py) specifies the execution order, simulation sizes and comparison tolerances. It checks columns, labels, order and numeric values. The absolute tolerance of $10^{-8}$ in probability units corresponds to $10^{-6}$ percentage points. Thresholds near flat objective maxima have a separate tolerance. The tests compare independent recomputation with the saved values. Simulation uncertainty, quadrature error and optimization error are separate issues.

## Where each result comes from

The [main calculations](code/backend/) produce the [reference data](data/). [Analytic checks](code/verify_theory.py) cover clipping identities, risk bounds, sample allocation and budget assignments. [Local power calculations](code/check_power_approximations.py) compare asymptotic and finite-sample results at two resolutions.

| Display | Primary files in `data/` |
| --- | --- |
| Figure 1(a) and (b) | `multicenter_power.csv`, `heterogeneous_testing_power.csv` |
| Figure 1(c) and (d) | `privacy_settings_mean_risk.csv`, `unbalanced_MSE_comparison.csv` |
| Figure 2 | `weighting_common_budget.csv`, `weighting_heterogeneous_budget.csv` |
| S1 | `heterogeneous_testing_power.csv` |
| S2 | `clipping_power_comparisons.csv` |
| S3 | `release_likelihood.csv`, `multicenter_power.csv` |
| S4 | `huber_correspondence.csv`, `relative_efficacy.csv` |
| S5 | `testing_information.csv`, `record_clip_tuning.csv` |
| S6 | `balanced_MSE_comparison.csv` |
| S7 | `random_weighting_comparisons.csv` |
| S8 | `joining.csv`, `joining_frontiers.csv` |
| S9 | `partition_risk.csv` |
| S10 | `binary_comparison.csv` |
| Tables 1 and 2 | `finite_power_approximations.csv`, `multicenter_power.csv` |
| Tables 3 and 4 | `matched_orderings.csv`, `base_configuration.csv` |
| Tables 5 and 6 | `clipping_power_comparisons.csv`, `estimation_monte_carlo.csv` |
| Tables 7 and 8 | `monte_carlo.csv`, `heterogeneous_testing_MC.csv` |

Additional [testing results](extensions/results/) include Fisher information, calibrated powers, simulation checks and historical timings. The [estimation results](estimation/results/) include projection, pooled releases, Monte Carlo errors and empirical cohort comparisons. Their accompanying guides give units, designs and numerical methods.

## Attribution and reuse

The [UCI Heart Disease data](https://doi.org/10.24432/C52P4X) by Janosi, Steinbrunn, Pfisterer and Detrano (1989) are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This repository includes only aggregate counts and derived comparisons. [Data preparation and attribution](estimation/README.md#uci-heart-disease) describe the transformation.

External dependencies are [NumPy](https://numpy.org/), [SciPy](https://scipy.org/), [pandas](https://pandas.pydata.org/), [Matplotlib](https://matplotlib.org/) and [PyMuPDF](https://pymupdf.readthedocs.io/). Their respective licenses apply. PyMuPDF offers AGPL and commercial licensing. The authors have not specified a reuse license for the original code and synthetic results.
