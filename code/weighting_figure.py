"""Draw the one-column comparison of weighting rules from the archived MSE ratios."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator


# Dimensions and positions in PDF points.
WIDTH, HEIGHT = 234, 222
PANEL_WIDTH = 91
RULES = {
    "inverse_variance": ("Inverse-variance (optimal)", "#1768a3", "-"),
    "variance_scaled_min": ("Variance-scaled variant", "#148441", (0, (4, 1.5, 1, 1.5))),
    "privacy_adjusted": ("Li et al. weights", "#e67200", (0, (3, 1.75))),
    "sample_size": ("Sample-size", "#cb2b29", (0, (6, 1.6, 1, 1.6))),
    "equal": ("Equal", "#894ab2", (0, (1.1, 1.6))),
}
DETAIL = ("inverse_variance", "variance_scaled_min")
OVERVIEW = ("equal", "sample_size", "privacy_adjusted", *DETAIL)
STYLE = {
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.55,
    "axes.labelpad": 2.5,
    "axes.edgecolor": "#394150",
    "text.color": "#141923",
    "axes.labelcolor": "#141923",
    "xtick.color": "#141923",
    "ytick.color": "#141923",
}


def _style(key):
    label, color, pattern = RULES[key]
    return dict(
        label=label,
        color=color,
        linestyle=pattern,
        linewidth=1.25 if key == "inverse_variance" else 1.1,
        marker="o" if key == "variance_scaled_min" else None,
        markersize=2.45,
        markeredgewidth=0,
        markevery=12,
    )


def _panel(fig, left, data, x, *, detail):
    bottom, height = (58, 45) if detail else (126, 81)
    ax = fig.add_axes([left / WIDTH, bottom / HEIGHT, PANEL_WIDTH / WIDTH, height / HEIGHT])
    common = x == "epsilon"
    if common:
        ax.set_xscale("log")
    if not detail:
        ax.set_yscale("log")
    # The lower panels use exactly the same data as the top row.
    for key in (DETAIL if detail else OVERVIEW):
        ax.plot(data[x], data[key + "_ratio"], **_style(key))
    ax.set_xlim((0.0046, 2.2) if common else (-0.015, 1.016))
    ax.set_ylim((0.993, 1.065) if detail else (0.88, 39))
    xticks = [0.005, 0.02, 0.1, 0.5, 2] if common else [0, 0.2, 0.4, 0.6, 0.8, 1]
    yticks = [1, 1.03, 1.06] if detail else [1, 2, 5, 10, 30]
    for axis, ticks in [(ax.xaxis, xticks), (ax.yaxis, yticks)]:
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_minor_locator(NullLocator())
        axis.set_major_formatter(FuncFormatter(lambda value, pos: f"{value:g}"))
    ax.grid(axis="y", color="#d1d7dc", linewidth=0.4, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.2, width=0.55, pad=2, labelbottom=detail, labelleft=common)
    if common:
        ax.set_ylabel(
            "Detail near 1" if detail else r"Worst-case MSE / $R_C$",
            labelpad=2 if detail else 3,
        )
    if detail:
        ax.set_xlabel(r"Privacy budget $\varepsilon$" if common else r"Budget spread $h$")


def _legend(fig):
    positions = [(10, 24), (10, 12), (121, 24), (121, 12), (183, 12)]
    for key, (x, y) in zip(RULES, positions, strict=True):
        style = _style(key)
        style["markevery"] = [1]
        fig.add_artist(
            Line2D(
                [x / WIDTH, (x + 8) / WIDTH, (x + 16) / WIDTH],
                [y / HEIGHT] * 3,
                transform=fig.transFigure,
                **style,
            )
        )
        fig.text(
            (x + 20) / WIDTH, (y - 0.5) / HEIGHT, style["label"], fontsize=7.25, va="center"
        )


def weighting_figure(read):
    """Compare all five rules and magnify the variance-scaled variant and optimum."""
    columns = [
        (32, "weighting_common_budget", "epsilon", "(a) Common budget"),
        (137, "weighting_heterogeneous_budget", "h", "(b) Budget heterogeneity"),
    ]
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
        for left, name, x, title in columns:
            data = read(name)
            _panel(fig, left, data, x, detail=False)
            fig.text(
                (left + PANEL_WIDTH / 2) / WIDTH, 213 / HEIGHT, title,
                ha="center", fontweight="bold", fontsize=7.95,
            )
            _panel(fig, left, data, x, detail=True)
        fig.text(
            129 / WIDTH, 110 / HEIGHT, "Variance-scaled variant and optimum",
            fontsize=7.6, fontweight="bold", ha="center",
        )
        _legend(fig)
    return fig
