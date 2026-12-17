"""Finite-sample comparisons using common privatized summaries in each design."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from dp_engine import (
    convolve_types,
    kstar,
    linear_power,
    llr_span,
    lrt_power,
    make_release,
    np_calibrate,
    physical_density,
)
from scipy.integrate import quad
from scipy.special import ndtr
from scipy.stats import norm


def design(groups, M=1024, Q=16384, noise="laplace", delta=0.2, alpha=0.05):
    """Calibrate three statistics for a list of (n, epsilon, count) groups.

    The Gaussian comparison matches noise variance to Laplace for the same
    epsilon, so that the actual zCDP budget is epsilon**2 / 4.
    """
    groups = list(groups)
    if not groups or any(
        min(n, e, c) <= 0 or int(n) != n or int(c) != c for n, e, c in groups
    ):
        raise ValueError(
            "Specify positive integer sizes and counts, and positive budgets"
        )
    if delta <= 0 or Q < 2:
        raise ValueError("Positive separation and at least two bins are required")
    types = []
    for n, e, count in groups:
        k = kstar(n * e**2)
        r0, r1 = [
            make_release(n, k, e, mu, M, noise, np.sqrt(8) / e, deriv=False)
            for mu in (-delta / 2, delta / 2)
        ]
        types.append((r0, r1, count))
    span = max(hi - lo for lo, hi in (llr_span(a, b) for a, b, _ in types))
    cal = {"lrt": lrt_power(types, span / Q, alpha)}
    for name, clip in (("sum", False), ("clipped", True)):
        # Use a common lattice in units of k_i U_i. Limit the aggregate
        # support to about 2.5 million nodes for the infinite-support sum.
        H = min(2 * kstar(n * e**2) / M for n, e, _ in groups)
        tail = 180 if noise == "laplace" else 24 * np.sqrt(8)
        width = sum(
            count * kstar(n * e**2) * (2 * n + (0 if clip else tail / e))
            for n, e, count in groups
        )
        H = max(H, width / 2.5e6)
        laws = [[], []]
        for (n, e, count), (a, b, _) in zip(groups, types):
            for j, r in enumerate((a, b)):
                dist, offset = physical_density(
                    r, kstar(n * e**2), 1, H, clip=clip, n=n
                )
                laws[j].append((dist, offset, count))
        cal[name] = linear_power(*laws, H, alpha)
    return cal, types


def powers(groups, **kwargs):
    cal, _ = design(groups, **kwargs)
    p = {name: c["power"] for name, c in cal.items()}
    p["lrt_minus_sum_pp"] = 100 * (p["lrt"] - p["sum"])
    p["lrt_minus_clipped_pp"] = 100 * (p["lrt"] - p["clipped"])
    return p


def large():
    for n in (4, 16, 64):
        m = 1024 // n
        eps = 1 / np.sqrt(n)
        yield dict(
            n=n, m=m, eps=eps, q=1, **powers([(n, eps, m)], M=512 if n == 64 else 1024)
        )


def heterogeneous():
    for j in range(0, 19, 2):
        ns = [20 + j] * 5 + [20 - j] * 5
        groups = [(n, 0.5, c) for n, c in Counter(ns).items()]
        yield dict(path="size", x=j, alignment="common", **powers(groups))
    for h in np.linspace(0, 1, 9):
        for align, sign in [
            ("larger_budget_at_large", 1),
            ("larger_budget_at_small", -1),
        ]:
            groups = [(32, 0.5 * 2 ** (sign * h), 5), (8, 0.5 * 2 ** (-sign * h), 5)]
            yield dict(path="budget_alignment", x=h, alignment=align, **powers(groups))


def gaussian():
    for m in (2, 5, 10, 20, 50, 100, 200):
        n = 200 // m
        yield dict(
            n=n, m=m, zcdp=0.0625, **powers([(n, 0.5, m)], noise="gaussian", Q=32768)
        )


def counterexample():
    """Density for S=clip(N(theta,1),-1,1) plus independent N(0,1) noise."""

    def density(t, theta):
        interior = quad(
            lambda x: norm.pdf(x - theta) * norm.pdf(t - x), -1, 1, epsabs=1e-13
        )[0]
        return (
            interior
            + ndtr(-1 - theta) * norm.pdf(t + 1)
            + ndtr(theta - 1) * norm.pdf(t - 1)
        )

    for t in [1.25, 2.5]:
        yield dict(t=t, lr=density(t, 0.5) / density(t, -0.5))


def one_sided():
    """The release is centered at 0, with a design alternative of 0.2."""
    M, Q = 1024, 16384
    for n, m in [(20, 10), (4, 50)]:
        e = 0.5
        k = kstar(n * e * e)
        null = make_release(n, k, e, 0.0, M, deriv=False)
        fixed = make_release(n, k, e, 0.2, M, deriv=False)
        for d in [0.05, 0.1, 0.2, 0.3, 0.4]:
            alt = make_release(n, k, e, d, M, deriv=False)
            row = dict(n=n, m=m, eps=e, k=k, delta_true=d)
            # The same null and true alternative masses are used for both
            # likelihood orderings, independent of the design alternative.
            for name, rel in [("fixed_lrt", fixed), ("oracle_lrt", alt)]:
                g = np.log(rel.f) - np.log(null.f)
                j = np.rint(g * Q / np.ptp(g)).astype(np.int64)
                pmfs = [np.bincount(j - j.min(), weights=r.mass) for r in (null, alt)]
                p0, p1 = [convolve_types([(p, int(j.min()), m)])[0] for p in pmfs]
                row[name] = np_calibrate(p0, p1)["power"]
            for name, clip in [("sum", False), ("clipped", True)]:
                H = max(k * 2 / M, m * k * (2 * n + (0 if clip else 180 / e)) / 2.5e6)
                a, b = [physical_density(r, k, 1, H, clip=clip) for r in (null, alt)]
                row[name] = linear_power([(*a, m)], [(*b, m)], H)["power"]
            row["oracle_minus_fixed_pp"] = 100 * (row["oracle_lrt"] - row["fixed_lrt"])
            yield row


def simulation():
    """Independent continuous draws, with grid-calibrated cutoffs and linear LLR interpolation."""
    for label, groups, draws, seed, M in [
        ("large", [(64, 0.125, 16)], 100000, 20261125, 512),
        ("size18", [(38, 0.5, 5), (2, 0.5, 5)], 200000, 20261126, 1024),
    ]:
        cal, types = design(groups, M=M)
        rng = np.random.default_rng(seed)
        tables = [(a.x, np.log(b.f) - np.log(a.f)) for a, b, _ in types]
        for hyp, mu in [("H0", -0.1), ("H1", 0.1)]:
            counts = Counter()
            for start in range(0, draws, 2000):
                batch = min(2000, draws - start)
                stats = {name: np.zeros(batch) for name in cal}
                for (n, e, count), (grid, ell) in zip(groups, tables):
                    k = kstar(n * e * e)
                    for _ in range(count):
                        X = rng.normal(mu, 1, (batch, n))
                        U = np.clip(X / k, -1, 1).sum(1) + rng.laplace(0, 2 / e, batch)
                        stats["lrt"] += np.interp(U, grid, ell)
                        stats["sum"] += k * U
                        stats["clipped"] += k * np.clip(U, -n, n)
                for name, t in stats.items():
                    counts[name] += int(np.count_nonzero(t > cal[name]["cutoff"]))
            for name, c in cal.items():
                p = counts[name] / draws
                yield dict(
                    design=label,
                    seed=seed,
                    draws=draws,
                    hypothesis=hyp,
                    test=name,
                    numerical=c["size" if hyp == "H0" else "power"],
                    empirical=p,
                    mc_se=np.sqrt(p * (1 - p) / draws),
                )


if __name__ == "__main__":
    cases = [large, heterogeneous, gaussian, counterexample, one_sided, simulation]
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "case", nargs="?", default="all", choices=["all"] + [f.__name__ for f in cases]
    )
    args = parser.parse_args()
    out = Path(__file__).resolve().parent / "results"
    out.mkdir(exist_ok=True)
    for f in cases:
        if args.case in ("all", f.__name__):
            df = pd.DataFrame(f())
            df.to_csv(out / (f.__name__ + ".csv"), index=False)
            print(df.to_string(index=False), flush=True)
