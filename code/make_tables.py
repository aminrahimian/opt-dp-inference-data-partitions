#!/usr/bin/env python3
"""Regenerate the eight numerical tables from saved or recomputed results."""

from pathlib import Path

import pandas as pd

P = Path(__file__).resolve().parents[1]
D = P / "data"


def df(s):
    return pd.read_csv(D / (s + ".csv"))


def table(caption, label, cols, head, rows):
    return (
        "\\begin{table}[htbp]\\centering\n\\caption{"
        + caption
        + "}\\label{"
        + label
        + "}\n\\begin{tabular}{"
        + cols
        + "}\\toprule\n"
        + head
        + r" \\ \midrule"
        + "\n"
        + "\n".join(rows)
        + "\n"
        + r"\bottomrule\end{tabular}\end{table}"
        + "\n"
    )


s = r"\section{Numerical verification}\label{sec:verification}" + "\n"
a = df("finite_power_approximations")
rows = []
for path, title in [("balanced", "Balanced sizes"), ("unequal", "Unequal sizes")]:
    t = a[a.path == path]
    if len(t) == 0:
        print(a.path.unique())
        continue
    rows.append(
        title
        + " & "
        + f"{t.sum_abs_error.max():.8f} & {t.lr_abs_error.max():.8f}"
        + r" \\"
    )
s += table(
    "Maximum absolute differences between local-power expressions and numerically calibrated powers in panels (a) and (b) of Figure~\\ref{fig:partition-power}. The table reports numerically evaluated discrepancies for the displayed\nfinite designs.",
    "tab:approximation",
    "lrr",
    "Design & Sum test & Likelihood-ratio test",
    rows,
)
p = df("multicenter_power")
rows = [
    f"{r.m:.0f} & {r.n:.0f} & {r.vector_power:.6f} & {r.sum_power:.6f} & {r.capped_power:.6f}"
    + r" \\"
    for r in p.itertuples()
]
s += table(
    "Powers for balanced Gaussian designs, $N=200$, $\\Delta=0.2$, $\\varepsilon=0.5$, and significance level $0.05$. The reference power for the test based on a pooled statistic privatized once is $0.764019$. All center-level tests use the same privatized statistics.",
    "tab:power",
    "rrrrr",
    "$m$ & $n_i$ & Likelihood ratio & Raw sum & Clipped sum",
    rows,
)
s += "\\clearpage\n"
m = df("matched_orderings")
rows = []
for r in m.itertuples():
    title = "Opposite ordering" if r.assignment == "opposite_order" else "Same ordering"
    for k, lab in [
        ("optimal", "Inverse-variance (optimal)"),
        ("sample_size", "Sample-size"),
        ("equal", "Equal"),
        ("min", "Li et al. weights"),
        ("scaled_min", "Variance-scaled variant"),
    ]:
        rows.append(
            title
            + " & "
            + lab
            + " & "
            + f"{getattr(r, k + '_mse'):.9f} & {getattr(r, k + '_ratio'):.3f}"
            + r" \\"
        )
        title = ""
s += table(
    "Assignment of the fixed multisets in Table~\\ref{tab:base}. Absolute worst-case MSEs and ratios to the inverse-variance MSE are shown together. The same-order equal-weight case is deliberately extreme; its MSE exceeds the constant estimator's $1/4$. Our variance-scaled variant remains near the optimum in both assignments.",
    "tab:assignments",
    "llrr",
    "Assignment & Weighting rule & MSE & MSE / optimum",
    rows,
)
b = df("base_configuration")
rows = [
    f"{r.i:.0f} & {r.n_i:.0f} & {r.epsilon_i:.3g} & {r.variance:.6f} & {r.optimal_weight:.5f}"
    + r" \\"
    for r in b.itertuples()
]
s += table(
    "Ten-center base design, $N=2935$. Sizes and budgets are oppositely ordered. The final column gives the minimum-MSE fixed linear weights for this assignment. Reversing the budget assignment preserves both multisets.",
    "tab:base",
    "rrrrr",
    "$i$ & $n_i$ & $\\varepsilon_i$ & $v_i$ & $w_i^\\star$",
    rows,
)
s += "\\clearpage\n"
c = df("clipping_power_comparisons")
a = c[c.choice == "efficacy_rule"].merge(
    c[c.choice == "fixed_c_005"], on=["m", "epsilon"], suffixes=("_selected", "_fixed")
)
rows = [
    f"{r.epsilon:g} & {r.m:.0f} & {r.power_selected:.6f} & {r.power_fixed:.6f} & {r.power_fixed - r.power_selected:+.6f}"
    + r" \\"
    for r in a.sort_values(["epsilon", "m"]).itertuples()
]
s += table(
    "Likelihood-ratio power at significance level $0.05$ for two pre-noise thresholds. The difference is power at fixed $c=0.05$ minus power at the linear optimum, calculated before rounding. It is positive in five of fifteen designs. $N=200$ and $\\Delta=0.2$ throughout.",
    "tab:clipping-choices",
    "rrrrr",
    "$\\varepsilon$ & $m$ & Power at $k^\\star$ & Power at $c=0.05$ & Difference",
    rows,
)
e = df("estimation_monte_carlo")
names = {
    "optimal": "Inverse-variance (optimal)",
    "inverse_variance": "Inverse-variance (optimal)",
    "sample": "Sample-size",
    "sample_size": "Sample-size",
    "equal": "Equal",
}
rows = [
    names.get(r.method, r.method)
    + " & "
    + f"{r.exact_MSE:.8f} & {r.MC_MSE:.8f} & {r.SE:.8f}"
    + r" \\"
    for r in e.itertuples()
]
s += table(
    "Independent mean-estimation simulation at $\\theta=1/2$ for the base design. Each estimate uses $200{,}000$ Bernoulli--Laplace samples. SE is the empirical standard error of the average squared error.",
    "tab:mean-mc",
    "lrrr",
    "Weights & Analytic MSE & Simulated MSE & SE",
    rows,
)
s += "\\clearpage\n"
for filename, label, title in [
    (
        "monte_carlo",
        "tab:mc",
        "Balanced-design simulation, $10^6$ samples per hypothesis and partition.",
    ),
    (
        "heterogeneous_testing_MC",
        "tab:new-mc",
        "Heterogeneous-design simulation, $500{,}000$ samples per hypothesis and design.",
    ),
]:
    d = df(filename)
    s += (
        r"\begin{longtable}{llrrrr}"
        + "\n\\caption{"
        + title
        + " SE measures Monte Carlo uncertainty and excludes discretization error. Difference/SE is the simulated probability minus its numerical target, divided by SE. Numerical targets are $0.05$ under the null and the calibrated powers under the alternative.}\\label{"
        + label
        + r"}\\"
        + "\n"
        + r"\toprule Design & Test/hypothesis & Numerical & Simulated & SE & Difference/SE \\ \midrule\endfirsthead"
        + "\n"
        + r"\toprule Design & Test/hypothesis & Numerical & Simulated & SE & Difference/SE \\ \midrule\endhead"
        + "\n"
    )
    for r in d.itertuples():
        if filename == "monte_carlo":
            design = f"$m={r.m}$"
        else:
            design = (
                f"Sizes $j={r.x:g}$"
                if r.path == "size"
                else (
                    "Same order"
                    if r.alignment == "larger_budget_at_large"
                    else "Opposite order"
                )
            )
        method = {
            "vector": "LR",
            "sum": "Sum",
            "capped": "Clipped sum",
            "lr": "LR",
        }.get(r.method, r.method)
        method = method.replace("_", " ")
        s += (
            design
            + " & "
            + method
            + "/"
            + str(r.hypothesis).replace("_", "")
            + " & "
            + f"{r.numerical_probability:.6f} & {r.estimate:.6f} & {r.SE:.6f} & {r.standardized_difference:+.2f}"
            + r" \\"
            + "\n"
        )
    s += r"\bottomrule\end{longtable}" + "\n"
(P / "tables").mkdir(exist_ok=True)
(P / "tables/numerical_tables.tex").write_text(s, encoding="utf8")
print("Wrote tables/numerical_tables.tex.")
