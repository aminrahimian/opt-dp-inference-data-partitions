#!/usr/bin/env python3
"""Generate each panel separately from archived numerical data; assemble panels with PyMuPDF."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import fitz
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIG = ROOT / "figures"
plt.rcParams.update(
    {
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "lines.linewidth": 1.25,
        "lines.markersize": 3,
    }
)
FIG.mkdir(parents=True, exist_ok=True)


def read(s):
    return pd.read_csv(DATA / (s + ".csv"))


def panel(mark="", height=1.9):
    f = plt.figure(figsize=(3.25, height))
    a = f.add_axes([0.19, 0.24, 0.78, 0.68])
    a.spines["right"].set_visible(False)
    a.spines["top"].set_visible(False)
    a.tick_params(length=2.4, width=0.65)
    if mark:
        f.text(0.02, 0.97, mark, va="top", fontweight="bold")
    return f, a


def logs(a, axis="x", ticks=None):
    getattr(a, "set_" + axis + "scale")("log")
    o = a.xaxis if axis == "x" else a.yaxis
    if ticks:
        o.set_major_locator(FixedLocator(ticks))
    o.set_major_formatter(FuncFormatter(lambda x, p: f"{x:g}"))
    o.set_minor_locator(NullLocator())


def save(f, s):
    f.savefig(
        FIG / (s + ".pdf"),
        metadata={"CreationDate": None, "ModDate": None, "Author": None},
    )
    f.savefig(FIG / (s + ".png"), dpi=220)
    plt.close(f)


def legend(a, s, width=6.75, height=0.34, ncol=3):
    h, l = a.get_legend_handles_labels()
    f = plt.figure(figsize=(width, height))
    f.legend(
        h,
        l,
        loc="center",
        ncol=ncol,
        frameon=False,
        handlelength=2,
        columnspacing=0.9,
        labelspacing=0.3,
    )
    save(f, s)


def assemble(name, panels, legends=None):
    legends = legends or []
    width = 486
    pw = 234
    gap = 18
    ds = [fitz.open(FIG / (s + ".pdf")) for s in panels]
    ph = max(d[0].rect.height for d in ds)
    # Three panels use a second row.
    if len(ds) == 3:
        ph = 2 * ph + 8
    ls = [fitz.open(FIG / (s + ".pdf")) for s in legends]
    lh = sum(d[0].rect.height for d in ls)
    out = fitz.open()
    pg = out.new_page(width=width, height=ph + lh)
    for j, d in enumerate(ds):
        x = (j % 2) * (pw + gap) if len(ds) > 1 else (width - pw) / 2
        y0 = (d[0].rect.height + 8) * (j // 2) if len(ds) == 3 else 0
        if len(ds) == 3 and j == 2:
            x = (width - pw) / 2
        pg.show_pdf_page(fitz.Rect(x, y0, x + pw, y0 + d[0].rect.height), d, 0)
    y = ph
    for d in ls:
        pg.show_pdf_page(fitz.Rect(0, y, width, y + d[0].rect.height), d, 0)
        y += d[0].rect.height
    out.save(FIG / (name + ".pdf"))
    pg.get_pixmap(matrix=fitz.Matrix(1.6, 1.6)).save(FIG / (name + ".png"))
    for d in ds + ls:
        d.close()
    out.close()


def weightlines(a, d, x):
    for key, sty, lab in [
        ("inverse_variance", "-", "Inverse variance"),
        ("privacy_adjusted", "--", "Minimum rule"),
        ("variance_scaled_min", (0, (5, 1, 1, 1)), "Variance-scaled minimum"),
        ("sample_size", "-.", "Sample size"),
        ("equal", ":", "Equal"),
    ]:
        a.plot(
            d[x],
            d[key + "_ratio"],
            linestyle=sty,
            label=lab,
            marker="." if key == "variance_scaled_min" else None,
            markevery=12,
        )


# Figure 1
D = read("multicenter_power")
f, a = panel("(a)")
for col, sty, m, lab in [
    ("vector_power", "-", "o", "Center-level: likelihood ratio"),
    ("sum_power", "--", "s", "Center-level: sum"),
    ("pooled_power", "-.", None, "Central: pooled statistic"),
]:
    a.plot(D.m, D[col], ls=sty, marker=m, label=lab)
logs(a, ticks=[1, 5, 20, 50, 200])
a.set_ylim(0.08, 0.82)
a.set_xlabel(r"Number of centers $m$")
a.set_ylabel("Power at size 0.05")
legend(a, "legend1", height=0.25, ncol=3)
save(f, "fig1a")
D = read("heterogeneous_testing_power").query("path=='size'")
f, a = panel("(b)")
for col, sty, m in [
    ("lr_power", "-", "o"),
    ("sum_power", "--", "s"),
    ("central_power", "-.", None),
]:
    a.plot(D.n_large, D[col], ls=sty, marker=m)
a.set_ylim(0.32, 0.82)
a.set_xticks([20, 24, 28, 32, 36, 38])
a.set_xlabel(r"Larger-center size $n_{\rm large}$")
a.set_ylabel("Power at size 0.05")
save(f, "fig1b")
assemble("fig1_power", ["fig1a", "fig1b"], ["legend1"])
# Figure 2, two distinct comparisons, one compact two-row legend per panel.
D = read("privacy_settings_mean_risk")
f, a = panel("(a)")
for col, sty, m, lab in [
    ("center_MSE", "-", "o", "Center-level"),
    ("local_MSE", "--", None, "Local"),
    ("central_MSE", "-.", None, "Central"),
    ("nonprivate_MSE", ":", None, "Nonprivate"),
]:
    a.plot(D.m, D[col], ls=sty, marker=m, markevery=3, label=lab)
logs(a, ticks=[1, 10, 100, 1000])
logs(a, "y", [0.00025, 0.001, 0.004, 0.01])
a.set_ylim(0.00019, 0.012)
a.set_xlabel(r"Number of centers $m$")
a.set_ylabel("Worst-case MSE")
legend(a, "legend2a", width=3.25, height=0.37, ncol=2)
save(f, "fig2a")
D = read("unbalanced_MSE_comparison")
f, a = panel("(b)")
for e, sty in zip([0.005, 0.05, 0.5], ["-", "--", "-."]):
    t = D[D.epsilon == e]
    a.plot(
        t.largest_center_fraction,
        t.MSE_inflation,
        ls=sty,
        label=rf"$\varepsilon={e:g}$",
    )
t = D[D.epsilon == 0.005]
a.plot(t.largest_center_fraction, t.privacy_limit_MSE_inflation, ls=":", label=r"$1/H$")
logs(a, "y", [1, 2, 5, 10])
a.set_ylim(0.95, 10.6)
a.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
a.set_xlabel(r"Largest-center fraction $n_{\max}/N$")
a.set_ylabel(r"MSE ratio $R_C/R_P$")
legend(a, "legend2b", width=3.25, height=0.37, ncol=2)
save(f, "fig2b")
# combine two legends beside each other, without rescaling their text.
assemble("legend2", ["legend2a", "legend2b"])
assemble("fig2_mse", ["fig2a", "fig2b"], ["legend2"])
# Figure 3
D = read("weighting_common_budget")
f, a = panel("(a)")
weightlines(a, D, "epsilon")
logs(a, ticks=[0.005, 0.02, 0.1, 0.5, 2])
logs(a, "y", [1, 2, 5, 10, 30])
a.set_ylim(0.92, 37)
a.set_xlabel(r"Common privacy budget $\varepsilon$")
a.set_ylabel(r"MSE / minimum linear MSE")
legend(a, "legend3", height=0.4, ncol=3)
save(f, "fig3a")
D = read("weighting_heterogeneous_budget")
f, a = panel("(b)")
weightlines(a, D, "h")
a.set_xlim(0, 1)
a.set_ylim(0.65, 1.04 * max(D.sample_size_ratio.max(), D.equal_ratio.max()))
a.set_xlabel(r"Budget heterogeneity $h$")
a.set_ylabel("MSE / minimum linear MSE")
save(f, "fig3b")
assemble("fig3_weights", ["fig3a", "fig3b"], ["legend3"])


# Supplementary panels, each retains its relevant legend.
def finish(f, a, s, ncol=2):
    legend(a, s + "_legend", width=3.25, height=0.62, ncol=ncol)
    save(f, s + "_panel")
    assemble(s, [s + "_panel"], [s + "_legend"])


D = read("heterogeneous_testing_power").query("path=='budget_alignment'")
f, a = panel()
for v, ls, lab in [
    ("larger_budget_at_large", "-", "Larger budgets at larger centers"),
    ("larger_budget_at_small", "--", "Larger budgets at smaller centers"),
]:
    t = D[D.alignment == v]
    a.plot(t.x, t.lr_power, ls=ls, marker="o", label=lab)
a.set_xlabel(r"Budget contrast $h$")
a.set_ylabel("Likelihood-ratio power")
finish(f, a, "figS1", 1)
D = read("clipping_power_comparisons")
for e, label, stem in [(0.25, "(a)", "025"), (0.5, "(b)", "05"), (1.0, "(c)", "1")]:
    f, a = panel(label)
    for name, ls, lab in [
        ("efficacy_rule", "-", "Selected threshold"),
        ("fixed_c_005", "--", r"$c=0.05$"),
        ("fixed_c_040", "-.", r"$c=0.40$"),
        ("published_c_epsilon", ":", r"$c=\varepsilon$"),
    ]:
        t = D[(D.epsilon == e) & (D.choice == name)]
        a.plot(t.m, t.power, ls=ls, marker="o", label=lab)
    logs(a, ticks=[1, 5, 10, 20, 50])
    a.set_ylim(0.07, 0.90)
    a.set_xlabel(r"Number of centers $m$")
    a.set_ylabel("Likelihood-ratio power")
    legend(a, "legendS2", width=6.75, height=0.42, ncol=2)
    save(f, "figS2_" + stem)
assemble("figS2", ["figS2_025", "figS2_05", "figS2_1"], ["legendS2"])
D = read("release_likelihood")
f, a = panel("(a)")
for col, ls, lab in [
    ("normalized_llr", "-", "Log-likelihood ratio"),
    ("capped_linear", "--", "Clipped statistic"),
    ("raw_linear", ":", "Unclipped statistic"),
]:
    a.plot(D.released_over_bound, D[col], ls=ls, label=lab)
a.set_xlim(-3, 3)
a.set_ylim(-1.55, 1.55)
a.set_yticks([-1, 0, 1])
a.set_xlabel(r"$T_i/(n_i c_i)$")
a.set_ylabel("Normalized value")
legend(a, "legendS3a", width=3.25, height=0.55, ncol=1)
save(f, "figS3a")
D = read("multicenter_power")
f, a = panel("(b)")
a.plot(D.m, 100 * (D.vector_power - D.sum_power), label="Likelihood ratio")
a.plot(
    D.m,
    100 * (D.capped_power - D.sum_power),
    ls="--",
    label="Sum of clipped statistics",
)
logs(a, ticks=[1, 5, 20, 50, 200])
a.set_xlabel(r"Number of centers $m$")
a.set_ylabel("Power gain (percentage points)")
legend(a, "legendS3b", width=3.25, height=0.55, ncol=1)
save(f, "figS3b")
assemble("legendS3", ["legendS3a", "legendS3b"])
assemble("figS3", ["figS3a", "figS3b"], ["legendS3"])
D = read("huber_correspondence")
f, a = panel("(a)")
a.plot(D.q, D.k_star)
logs(a, ticks=[0.1, 1, 10, 100, 1000])
logs(a, "y", [0.01, 0.1, 1])
a.set_xlabel(r"$q=n\varepsilon^2$")
a.set_ylabel(r"Clipping threshold $k^\star(q)$")
save(f, "figS4a")
D = read("relative_efficacy")
f, a = panel("(b)")
t = D[D.n == D.n.iloc[0]]
a.plot(t.q, t.fixed_small, label=r"Fixed $c=0.05$")
a.plot(t.q, t.fixed_large, ls="--", label=r"Fixed $c=0.40$")
for n, ls in [(25, "-."), (100, ":"), (400, (0, (5, 1, 1, 1)))]:
    t = D[D.n == n]
    a.plot(t.q, t.canonne_clamp, ls=ls, label=rf"$c=\varepsilon$, $n={n}$")
logs(a, ticks=[0.1, 1, 10, 100, 1000])
a.set_xlabel(r"$q=n\varepsilon^2$")
a.set_ylabel("Relative linear efficacy")
legend(a, "legendS4", height=0.42, ncol=3)
save(f, "figS4b")
assemble("figS4", ["figS4a", "figS4b"], ["legendS4"])
D = read("testing_information")
f, a = panel("(a)")
a.plot(D.m, D.Fisher_retention, label="Fisher-information ratio")
a.plot(D.m, D.linear_retention, ls="--", label="Linear-efficacy ratio")
logs(a, ticks=[1, 5, 10, 20, 50])
a.set_xlabel(r"Number of centers $m$")
a.set_ylabel("Relative criterion")
legend(a, "legendS5", height=0.25, ncol=2)
save(f, "figS5a")
D = read("record_clip_tuning")
f, a = panel("(b)")
a.plot(D.k, D.vector_power)
logs(a, ticks=[0.01, 0.05, 0.2, 1])
a.set_xlabel(r"Clipping threshold $k$")
a.set_ylabel("Likelihood-ratio power")
save(f, "figS5b")
assemble("figS5", ["figS5a", "figS5b"], ["legendS5"])
D = read("balanced_MSE_comparison")
f, a = panel()
for e, ls in zip([0.005, 0.05, 0.5], ["-", "--", "-."]):
    t = D[D.epsilon == e]
    a.plot(t.m, t.MSE_inflation, ls=ls, label=rf"$\varepsilon={e:g}$")
a.plot(t.m, t.m, ls=":", label=r"Limit $m$")
logs(a, ticks=[1, 10, 100, 1000])
logs(a, "y", [1, 10, 100, 1000])
a.set_xlabel(r"Number of centers $m$")
a.set_ylabel(r"MSE ratio $R_C/R_P$")
finish(f, a, "figS6")
D = read("random_weighting_comparisons")
for rho, lab, s in [(-0.8, "(a)", "neg"), (0, "(b)", "zero"), (0.8, "(c)", "pos")]:
    f, a = panel(lab)
    t = D[D.rho == rho]
    for col, ls, title in [
        ("privacy_adjusted_ratio", "--", "Minimum rule"),
        ("variance_scaled_min_ratio", "-", "Variance-scaled minimum"),
        ("sample_size_ratio", "-.", "Sample size"),
        ("equal_ratio", ":", "Equal"),
    ]:
        vals = np.sort(t[col])
        a.step(
            vals,
            np.arange(1, len(vals) + 1) / len(vals),
            where="post",
            ls=ls,
            label=title,
        )
    logs(a, ticks=[1, 10, 100, 1000, 10000])
    a.set_xlabel("MSE / minimum linear MSE")
    a.set_ylabel("Fraction of designs")
    legend(a, "legendS7", width=6.75, height=0.42, ncol=2)
    save(f, "figS7_" + s)
assemble("figS7", ["figS7_neg", "figS7_zero", "figS7_pos"], ["legendS7"])
D = read("joining")
B = read("joining_frontiers")
f, a = panel()
q = D.pivot(index="epsilon0", columns="n0", values="optimal_relative_change")
im = a.pcolormesh(q.columns, q.index, 100 * q.values, shading="auto")
a.plot(B.n0, B.equal_budget_boundary, ls="--", label="Equal-weight boundary")
a.plot(B.n0, B.sample_budget_boundary, ls="-", label="Sample-weight boundary")
logs(a, ticks=[10, 100, 1000])
logs(a, "y", [0.005, 0.05, 0.5, 2])
a.set_ylim(0.005, 2)
a.set_xlabel(r"New-center size $n_0$")
a.set_ylabel(r"New-center budget $\varepsilon_0$")
f.colorbar(im, ax=a, pad=0.03, label="Optimal MSE change (%)")
finish(f, a, "figS8")
D = read("partition_risk")
f, a = panel()
for col, ls, lab in [
    ("holder_separate", "-", "Separate center means"),
    ("holder_pooled_same_partition", "--", "Matched pooled mean"),
    ("constant_half", ":", "Constant estimator 1/2"),
    ("nonprivate", "-.", "Nonprivate mean"),
]:
    a.plot(D.m, D[col], ls=ls, label=lab)
logs(a, ticks=[1, 10, 100, 1000])
logs(a, "y", [0.00025, 0.01, 0.25, 8])
a.set_xlabel(r"Number of centers $m$")
a.set_ylabel("Worst-case MSE")
finish(f, a, "figS9")
D = read("binary_comparison")
f, a = panel()
a.plot(D.h, D.gap)
a.set_xlabel(r"Heterogeneity $h$")
a.set_ylabel("Likelihood-ratio minus count power")
save(f, "figS10_panel")
assemble("figS10", ["figS10_panel"])
print(
    "Generated 3 main figures and 10 supplementary figures from saved numerical data."
)
