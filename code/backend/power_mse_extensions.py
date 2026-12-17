"""Heterogeneous-center power and exact MSE weights.

Heterogeneous likelihood
ratios are integrated on a common transform grid; sums use a common physical
scale, so differing clipping thresholds are not silently standardized away.
All finite-sample calculations retain nominal size alpha=0.05 with refinement.
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from compute import BASE_EPS, BASE_N, var
from numerics import calibrated_grid, gaussian_bins, huber_k, release, vector_power
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq
from scipy.integrate import cumulative_trapezoid, trapezoid

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RESOLUTIONS = [(512, 8192), (1024, 16384), (2048, 32768)]
ALPHA = 0.05


def write(name, rows):
    d = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    d.to_csv(DATA / (name + ".csv"), index=False)
    return d


def types_for(ns, eps):
    return [(int(n), float(e), int(c)) for (n, e), c in Counter(zip(ns, eps)).items()]


def common_llr_pmf(rel, dx):
    """Distribution of rounded log likelihood, with its tail atoms included."""
    f = rel.density(rel.x)
    ell = np.log(f) - np.log(f[::-1])
    if np.min(np.diff(ell)) < -1e-8:
        raise ArithmeticError("Nonmonotone log likelihood")
    ell = np.maximum.accumulate(ell)
    scale = float(ell[-1])
    J = int(np.ceil(scale / dx))
    edges = (np.arange(-J, J) + 0.5) * dx
    y = np.interp(edges, ell, rel.x)
    F = rel.cdf(y)
    F = np.where(edges < -scale, 0, F)
    F = np.where(edges >= scale, 1, F)
    p = np.diff(np.r_[0, F, 1])
    p = np.maximum(p, 0)
    p /= p.sum()
    return p, J


def heterogeneous_lr(groups, M, Q, mu=0.1, alpha=ALPHA):
    rels = [(release(n, huber_k(n * e * e), e, mu, M), count) for n, e, count in groups]
    maxscale = max(float(r.llr(r.n)) for r, c in rels)
    dx = 2 * maxscale / Q
    pmfs = [(*common_llr_pmf(r, dx), c) for r, c in rels]
    Jtotal = sum(J * c for p, J, c in pmfs)
    L = next_fast_len(2 * Jtotal + 1)
    ft = np.ones(L // 2 + 1, complex)
    for p, J, c in pmfs:
        ft *= rfft(p, L) ** c
    mass = irfft(ft, L)[: 2 * Jtotal + 1]
    if mass.min() < -1e-10:
        raise ArithmeticError("Negative convolution mass")
    ans = calibrated_grid(mass, -Jtotal * dx, dx, alpha)
    ans.update({"llr_grid_step": dx, "transform_cells": 2 * Jtotal + 1})
    return ans, rels


def heterogeneous_sum(groups, M, mu=0.1, alpha=ALPHA):
    """Test of sum_i T_i/Delta, not sum_i T_i/c_i.

    Gaussian-bin masses on each native clipping grid are deposited by linear
    interpolation on a common circular Fourier grid. Continuous Laplace noise
    is applied through its analytic characteristic function. Interpolation is
    a second approximation checked by refining M.
    """
    design = [(n, e, c, huber_k(n * e * e)) for n, e, c in groups]
    h = 2 * max(k for n, e, c, k in design) / M
    support = sum(n * c * k for n, e, c, k in design)
    bmax = max(2 * k / e for n, e, c, k in design)
    b2 = sum(c * (2 * k / e) ** 2 for n, e, c, k in design)
    half = support + max(45 * bmax, 30 * np.sqrt(b2))
    L = next_fast_len(int(np.ceil(2 * half / h)) + 1)
    if L % 2:
        L = next_fast_len(L + 1)
    om = 2 * np.pi * rfftfreq(L, h)
    ft = np.ones(len(om), complex)
    for n, e, c, k in design:
        p, _ = gaussian_bins(k, mu, M)
        x = k * (-1 + 2 * np.arange(M + 1) / M)
        at = x / h
        j = np.floor(at).astype(int)
        w = at - j
        arr = np.zeros(L)
        np.add.at(arr, j % L, p * (1 - w))
        np.add.at(arr, (j + 1) % L, p * w)
        ft *= rfft(arr) ** (n * c)
        ft *= np.exp(-c * np.log1p((2 * k / e * om) ** 2))
    f = np.fft.fftshift(irfft(ft, L)) / h
    x = (np.arange(L) - L // 2) * h
    if f.min() < -1e-10:
        raise ArithmeticError("Negative density")
    f = np.maximum(f, 0)
    f /= trapezoid(f, x)
    F = cumulative_trapezoid(f, x, initial=0)
    F /= F[-1]
    t = -float(np.interp(alpha, F, x))
    return {
        "power": 1 - float(np.interp(t, x, F)),
        "size": float(np.interp(-t, x, F)),
        "threshold": t,
        "endpoint_density": float(max(f[0], f[-1])),
        "sum_grid_step": h,
    }


def evaluate_design(ns, eps, M, Q):
    ns = np.asarray(ns, int)
    eps = np.asarray(eps, float)
    groups = types_for(ns, eps)
    v, rels = heterogeneous_lr(groups, M, Q)
    s = heterogeneous_sum(groups, M)
    return {
        "N": int(ns.sum()),
        "m": len(ns),
        "M": M,
        "Q": Q,
        "Delta": 0.2,
        "alpha": ALPHA,
        "lr_power": v["power"],
        "sum_power": s["power"],
        "lr_size": v["size"],
        "sum_size": s["size"],
        "lr_threshold": v["threshold"],
        "sum_threshold": s["threshold"],
        "lr_grid_step": v["llr_grid_step"],
        "sum_grid_step": s["sum_grid_step"],
        "aggregation_gap": v["power"] - s["power"],
        "sum_endpoint_density": s["endpoint_density"],
    }


def heterogeneity_studies():
    """Two controlled paths: sizes only and alignment of size with budgets."""
    config = []
    for j in range(0, 19, 2):
        ns = np.r_[np.repeat(20 + j, 5), np.repeat(20 - j, 5)]
        ep = np.repeat(0.5, 10)
        config.append(("size", float(j), "common", ns, ep))
    # Same multiset of sizes and budgets within each +/- alignment pair.
    for h in np.linspace(0, 1, 9):
        ns = np.r_[np.repeat(32, 5), np.repeat(8, 5)]
        for align in ["larger_budget_at_large", "larger_budget_at_small"]:
            sign = 1 if align == "larger_budget_at_large" else -1
            ep = np.r_[
                np.repeat(0.5 * 2 ** (sign * h), 5),
                np.repeat(0.5 * 2 ** (-sign * h), 5),
            ]
            config.append(("budget_alignment", float(h), align, ns, ep))
    parameters = []
    for path, x, align, ns, ep in config:
        for i, (n, e) in enumerate(zip(ns, ep), 1):
            parameters.append(
                {
                    "path": path,
                    "x": x,
                    "alignment": align,
                    "i": i,
                    "n_i": int(n),
                    "epsilon_i": e,
                    "k_i": huber_k(float(n * e * e)),
                }
            )
    write("heterogeneous_testing_designs", parameters)
    rows = []
    central = float(pd.read_csv(DATA / "multicenter_power.csv").iloc[0].pooled_power)
    for M, Q in RESOLUTIONS:
        for path, x, align, ns, ep in config:
            r = evaluate_design(ns, ep, M, Q)
            r.update(
                {
                    "path": path,
                    "x": x,
                    "alignment": align,
                    "n_large": int(max(ns)),
                    "n_small": int(min(ns)),
                    "epsilon_min": float(min(ep)),
                    "epsilon_max": float(max(ep)),
                }
            )
            # A matched scalar central reference is shown only for common budget.
            r["central_power"] = central if path == "size" else np.nan
            rows.append(r)
        print("Heterogeneous power refinement", M, Q, flush=True)
    allp = write("heterogeneous_testing_refinement", rows)
    final = allp[allp.M == RESOLUTIONS[-1][0]].copy()
    write("heterogeneous_testing_power", final)
    return final


def weighting_studies():
    def row(ns, ep):
        vv = var(ns, ep)
        p = 1 / vv
        w = p / p.sum()
        opt = 1 / p.sum()
        u = np.minimum(ns, ns * ns * ep * ep)
        # Same functional shape with the exact Bernoulli-Laplace crossover t=8.
        u8 = np.minimum(ns, ns * ns * ep * ep / 8)
        ws = {
            "inverse_variance": w,
            "privacy_adjusted": u / u.sum(),
            "variance_scaled_min": u8 / u8.sum(),
            "sample_size": ns / ns.sum(),
            "equal": np.ones(len(ns)) / len(ns),
        }
        out = {"minimum_MSE": opt}
        for name, ww in ws.items():
            mse = float(np.sum(ww * ww * vv))
            out[name + "_MSE"] = mse
            out[name + "_ratio"] = mse / opt
        return out

    common = []
    for e in np.unique(
        np.r_[np.geomspace(0.005, 2, 161), 0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1]
    ):
        r = row(BASE_N, np.repeat(e, len(BASE_N)))
        r["epsilon"] = e
        r["N"] = int(BASE_N.sum())
        r["m"] = len(BASE_N)
        common.append(r)
    write("weighting_common_budget", common)
    hetero = []
    g = float(np.exp(np.mean(np.log(BASE_EPS))))
    for h in np.linspace(0, 1, 101):
        ep = g * (BASE_EPS / g) ** h
        r = row(BASE_N, ep)
        r["h"] = h
        r["geometric_mean_epsilon"] = g
        hetero.append(r)
    write("weighting_heterogeneous_budget", hetero)
    raw = pd.read_csv(DATA / "random_configurations.csv")
    rows = []
    for (rho, rep), group in raw.groupby(["rho", "rep"], sort=True):
        ns = group.n.to_numpy(int)
        ep = group.epsilon.to_numpy(float)
        r = row(ns, ep)
        r["rho"] = rho
        r["rep"] = int(rep)
        rows.append(r)
    ran = write("random_weighting_comparisons", rows)
    summary = []
    for rho, t in ran.groupby("rho"):
        for method in [
            "privacy_adjusted",
            "variance_scaled_min",
            "sample_size",
            "equal",
        ]:
            vals = t[method + "_ratio"]
            summary.append(
                {
                    "rho": rho,
                    "method": method,
                    "median": vals.median(),
                    "q10": vals.quantile(0.1),
                    "q90": vals.quantile(0.9),
                    "maximum": vals.max(),
                }
            )
    write("random_weighting_summary", summary)
    # Derived mean-squared-error ratios, with the direction made explicit.
    b = pd.read_csv(DATA / "balanced_mean_information.csv")
    b["MSE_inflation"] = 1 / b.retention
    b["privacy_limit_MSE_inflation"] = b.m
    b["central_MSE"] = 1 / b.I_pool
    b["center_MSE"] = 1 / b.I_separate
    write("balanced_MSE_comparison", b)
    d = pd.read_csv(DATA / "unbalanced_mean_information.csv")
    d["MSE_inflation"] = 1 / d.retention
    d["privacy_limit_MSE_inflation"] = 1 / d.concentration
    d["largest_center_fraction"] = d.n_large / d.N
    d["central_MSE"] = 0.25 / d.N + 2 / (d.N * d.N * d.epsilon * d.epsilon)
    d["center_MSE"] = d.central_MSE / d.retention
    write("unbalanced_MSE_comparison", d)


def clipping_power_study():
    """Evaluate specified clipping choices in actual power, not just efficacy.

    Each curve uses an LRT calibrated at 0.05. The published c=epsilon choice
    borrows only that component, not its original testing procedure.
    """
    rows = []
    for M, Q in RESOLUTIONS:
        for e in [0.25, 0.5, 1.0]:
            for m in [1, 5, 10, 20, 50]:
                n = 200 // m
                choices = {
                    "efficacy_rule": huber_k(n * e * e),
                    "fixed_c_005": 0.05 / 0.2,
                    "fixed_c_040": 0.4 / 0.2,
                    "published_c_epsilon": e / 0.2,
                }
                for choice, k in choices.items():
                    rel = release(n, float(k), e, 0.1, M)
                    p = vector_power(rel, m, Q)
                    rows.append(
                        {
                            "N": 200,
                            "m": m,
                            "n_i": n,
                            "epsilon": e,
                            "Delta": 0.2,
                            "alpha": ALPHA,
                            "choice": choice,
                            "k": k,
                            "c": 0.2 * k,
                            "power": p["power"],
                            "size": p["size"],
                            "threshold": p["threshold"],
                            "M": M,
                            "Q": Q,
                        }
                    )
        print("Clipping-power refinement", M, Q, flush=True)
    allp = write("clipping_power_refinement", rows)
    write("clipping_power_comparisons", allp[allp.M == 2048].copy())


def heterogeneous_monte_carlo(R=500_000):
    """Independent checks of representative heterogeneous configurations."""
    df = pd.read_csv(DATA / "heterogeneous_testing_power.csv")
    designs = pd.read_csv(DATA / "heterogeneous_testing_designs.csv")
    chosen = [
        ("size", 0.0, "common"),
        ("size", 18.0, "common"),
        ("budget_alignment", 1.0, "larger_budget_at_large"),
        ("budget_alignment", 1.0, "larger_budget_at_small"),
    ]
    rows = []
    for case, (path, x, alignment) in enumerate(chosen):
        target = df[(df.path == path) & (df.x == x) & (df.alignment == alignment)].iloc[
            0
        ]
        config = designs[
            (designs.path == path) & (designs.x == x) & (designs.alignment == alignment)
        ].sort_values("i")
        ns = config.n_i.to_numpy(int)
        es = config.epsilon_i.to_numpy(float)
        ks = config.k_i.to_numpy(float)
        rels = [
            release(int(n), float(k), float(e), 0.1, 2048)
            for n, k, e in zip(ns, ks, es)
        ]
        for state, mu in [("H0", -0.1), ("H1", 0.1)]:
            seed = 20264003 + case * 2 + (state == "H1")
            rng = np.random.default_rng(seed)
            count_lr = count_sum = 0
            for start in range(0, R, 2500):
                r = min(2500, R - start)
                lr = np.zeros(r)
                ss = np.zeros(r)
                for n, k, e, rel in zip(ns, ks, es, rels):
                    X = rng.normal(mu, 1, (r, n))
                    U = np.clip(X / k, -1, 1).sum(1) + rng.laplace(0, 2 / e, r)
                    lr += rel.llr(U)
                    ss += k * U
                count_lr += int(np.count_nonzero(lr > target.lr_threshold))
                count_sum += int(np.count_nonzero(ss > target.sum_threshold))
            for method, count in [("lr", count_lr), ("sum", count_sum)]:
                est = count / R
                se = np.sqrt(est * (1 - est) / R)
                p = 0.05 if state == "H0" else float(target[method + "_power"])
                rows.append(
                    {
                        "path": path,
                        "x": x,
                        "alignment": alignment,
                        "hypothesis": state,
                        "method": method,
                        "R": R,
                        "rejects": count,
                        "estimate": est,
                        "SE": se,
                        "lower95": est - 1.96 * se,
                        "upper95": est + 1.96 * se,
                        "numerical_probability": p,
                        "standardized_difference": (est - p) / se,
                        "seed": seed,
                    }
                )
        print("Independent heterogeneous simulation", path, x, alignment, flush=True)
    write("heterogeneous_testing_MC", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--part", choices=["hetero", "weights", "clips", "mc", "all"], default="all"
    )
    p.add_argument("--draws", type=int, default=500000)
    a = p.parse_args()
    t = time.time()
    if a.part in ["hetero", "all"]:
        heterogeneity_studies()
    if a.part in ["weights", "all"]:
        weighting_studies()
    if a.part in ["clips", "all"]:
        clipping_power_study()
    if a.part in ["mc", "all"]:
        heterogeneous_monte_carlo(a.draws)
    print("Elapsed seconds", time.time() - t, flush=True)
