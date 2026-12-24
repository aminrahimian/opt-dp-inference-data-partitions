"""Draw the four partition comparisons at the paper's full text width."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator


# Positions and sizes are in PDF points, including the keys inside each panel.
WIDTH, HEIGHT = 486, 155
BOTTOM, PANEL_HEIGHT = 30, 87
BLUE, ORANGE, GREEN = "#036bb3", "#cd5400", "#128057"
DASH = (0, (3, 1.7))
DASH_DOT = (0, (4, 1.5, 1.25, 1.5))
DOT = (0, (1, 1.55))
BOX = dict(facecolor="white", edgecolor="none", pad=0, alpha=0.95)


def _text(fig, x, y, text, **kwargs):
    fig.text(x / WIDTH, y / HEIGHT, text, ha="center", va="center", **kwargs)


def _panel(fig, left, right, title, xlabel, *, label_x=None):
    mid = (left + right) / 2
    ax = fig.add_axes(
        [left / WIDTH, BOTTOM / HEIGHT, (right - left) / WIDTH, PANEL_HEIGHT / HEIGHT]
    )
    ax.spines[["top", "right"]].set_visible(False)
    for spine in ax.spines.values():
        spine.set_color("#36414c")
        spine.set_linewidth(0.55)
    ax.tick_params(length=2, width=0.5, pad=2, labelsize=8, colors="#121a22")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dae0e3", lw=0.36)
    _text(fig, mid, 126, title, fontsize=8.9)
    _text(fig, mid if label_x is None else label_x, 8, xlabel, fontsize=8.5)
    return ax


def _ticks(ax, direction, values, limits, *, log=False):
    if log:
        getattr(ax, f"set_{direction}scale")("log")
    axis = getattr(ax, f"{direction}axis")
    axis.set_ticks(values, labels=[f"{x:g}" for x in values])
    axis.set_minor_locator(NullLocator())
    getattr(ax, f"set_{direction}lim")(*limits)


def _plot(ax, x, y, color, style, marker=None, *, key=None, **kwargs):
    """Draw a series and, when requested, its matching in-panel legend entry."""
    ax.plot(
        x, y, color=color, ls=style, marker=marker, mec="white", mew=0.3, **kwargs
    )
    if key is None:
        return
    dx, dy, label = key
    fig = ax.figure
    left = ax.get_position().x0 + dx / WIDTH
    center = (BOTTOM + dy) / HEIGHT
    fig.add_artist(
        Line2D(
            [left + offset / WIDTH for offset in (0, 5.5, 11)],
            [center] * 3,
            transform=fig.transFigure,
            color=color, ls=style, lw=1.1,
            marker=marker, ms=2.8, markevery=[1], mec="white", mew=0.2,
        )
    )
    fig.text(
        left + 13.3 / WIDTH, center, label, va="center",
        fontsize=8, linespacing=0.96, bbox=BOX,
    )


def _power(fig, equal, unequal):
    a = _panel(fig, 17, 102, "(a) Power at size 0.05", r"Number of centers $m$")
    b = _panel(fig, 125, 211, "(b) Power at size 0.05", r"Larger-center size $n_{\rm large}$")
    # The same three procedures are shown in both panels. Share the key in (b).
    fig.text(
        b.get_position().x0 + 4 / WIDTH, (BOTTOM + 69) / HEIGHT,
        "Tests in (a) and (b)", fontsize=8, fontstyle="italic", va="center", bbox=BOX,
    )
    for ax, data, x, lr, pooled in [
        (a, equal, "m", "vector_power", "pooled_power"),
        (b, unequal, "n_large", "lr_power", "central_power"),
    ]:
        for column, color, style, marker, y, label in [
            (lr, BLUE, "-", "o", 50.5, "Likelihood-ratio test"),
            ("sum_power", ORANGE, DASH, "s", 41.25, "Raw-sum test"),
            (pooled, GREEN, DASH_DOT, None, 59.75, "Pooled test"),
        ]:
            _plot(
                ax, data[x], data[column], color, style, marker,
                key=(4, y, label) if ax is b else None,
                ms=2.9 if marker == "s" else 3.1,
            )
    _ticks(a, "x", [1, 5, 20, 50, 200], (0.83, 246), log=True)
    _ticks(a, "y", [0.2, 0.4, 0.6, 0.8], (0.08, 0.82))
    _ticks(b, "x", [20, 26, 32, 38], (19.3, 38.7))
    _ticks(b, "y", [0.4, 0.5, 0.6, 0.7, 0.8], (0.365, 0.82))


def _estimation(fig, equal, unequal):
    c = _panel(fig, 250, 357, "(c) Worst-case MSE", r"Number of centers $m$")
    d = _panel(
        fig, 387, 480, r"(d) MSE ratio $R_C/R_P$",
        r"Largest-center share $n_{\max}/N$", label_x=430,
    )
    for column, color, style, marker, key in [
        ("center_MSE", BLUE, "-", "o", (3, 57.7, "Privatized\ncenter means")),
        ("central_MSE", GREEN, DASH_DOT, None, (3, 41.2, "Privatized\npooled mean")),
        ("local_MSE", ORANGE, DASH, None, (3, 72.4, "Privatized observations")),
        ("nonprivate_MSE", "#71399b", DOT, None, (55.5, 16.1, "Nonprivate\nmean")),
    ]:
        _plot(c, equal.m, equal[column], color, style, marker, key=key, markevery=3)
    _ticks(c, "x", [1, 10, 100, 1000], (0.77, 1340), log=True)
    _ticks(c, "y", [0.00025, 0.001, 0.004, 0.01], (0.00019, 0.012), log=True)

    for epsilon, color, style, y in [
        (0.005, BLUE, "-", 81.5),
        (0.05, ORANGE, DASH, 72),
        (0.5, GREEN, DASH_DOT, 62.5),
    ]:
        data = unequal[unequal.epsilon == epsilon]
        _plot(
            d, data.largest_center_fraction, data.MSE_inflation, color, style,
            key=(50, y, rf"$\varepsilon={epsilon:g}$"),
            lw=1.43 if epsilon == 0.005 else 1.15,
        )
    # For any one allocation the limit 1/H is independent of epsilon.
    limit = unequal[unequal.epsilon == 0.005]
    _plot(
        d, limit.largest_center_fraction, limit.privacy_limit_MSE_inflation,
        "#16151b", DOT, key=(50, 53, "$1/H$"), lw=1.05,
    )
    _ticks(d, "x", [0.1, 0.3, 0.5, 0.7, 0.9], (0.075, 1.02))
    _ticks(d, "y", [1, 2, 5, 10], (0.92, 10.9), log=True)


def partition_figure(read):
    """Build Figure 1 from the four archived CSVs using the shared data reader."""
    with plt.rc_context(
        {"lines.linewidth": 1.14, "lines.markersize": 3.1, "text.color": "#131b24"}
    ):
        fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
        for left, right, title in [
            (1, 215, r"Gaussian mean testing ($N=200$)"),
            (226, 485, r"Bernoulli mean estimation ($N=1{,}000$)"),
        ]:
            _text(fig, (left + right) / 2, 147, title, fontsize=10, fontweight="bold")
            fig.add_artist(
                Line2D(
                    [left / WIDTH, right / WIDTH], [138 / HEIGHT] * 2,
                    transform=fig.transFigure, color="#85909a", lw=0.52,
                )
            )
        by_size = read("heterogeneous_testing_power").query("path == 'size'")
        _power(fig, read("multicenter_power"), by_size)
        _estimation(
            fig, read("privacy_settings_mean_risk"), read("unbalanced_MSE_comparison")
        )
    return fig
