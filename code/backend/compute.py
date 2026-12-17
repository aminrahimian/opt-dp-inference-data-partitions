"""Regenerate numerical tables, including independently evaluated tests."""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numerics import (
    efficacy,
    huber_k,
    normal_laplace_fisher,
    release,
    sum_power,
    vector_power,
)
from scipy.optimize import minimize_scalar
from scipy.special import expit, ndtr
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
MS = [1, 2, 4, 5, 10, 20, 25, 50]
SEED = 20261003
BASE_N = np.array([30, 45, 70, 100, 150, 220, 320, 450, 650, 900], int)
BASE_EPS = np.array([1.5, 1.0, 0.7, 0.4, 0.2, 0.1, 0.05, 0.025, 0.015, 0.008])


def csv(name, rows):
    d = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    d.to_csv(DATA / (name + ".csv"), index=False)
    return d


def var(n, eps, adj="record"):
    n = np.asarray(n)
    eps = np.asarray(eps)
    return (
        0.25 / n + 2 / (n * n * eps * eps) if adj == "record" else 0.25 / n + 2 / eps**2
    )


def evaluate(m, M, Q):
    n = 200 // m
    k = huber_k(n * 0.25)
    rel = release(n, k, 0.5, 0.1, M)
    s = sum_power(200, m, k, 0.5, 0.1, M)
    v = vector_power(rel, m, Q)
    c = s.copy() if m == 1 else vector_power(rel, m, Q, transform="capped")
    return {
        "m": m,
        "n": n,
        "N": 200,
        "epsilon": 0.5,
        "Delta": 0.2,
        "alpha": 0.05,
        "k": k,
        "q": n * 0.25,
        "M": M,
        "Q": Q,
        "vector_power": v["power"],
        "sum_power": s["power"],
        "capped_power": c["power"],
        "vector_threshold": v["threshold"],
        "sum_threshold": s["threshold"],
        "capped_threshold": c["threshold"],
        "vector_size_discrete": v["size"],
        "sum_size_numeric": s["size"],
        "capped_size_discrete": c["size"],
    }


def deterministic():
    rows = []
    for M, Q in [(512, 8192), (1024, 16384), (2048, 32768)]:
        for m in MS:
            rows.append(evaluate(m, M, Q))
        print(f"Convolution completed: M={M}, Q={Q}", flush=True)
    allp = csv("convolution_refinement", rows)
    final = allp[allp.M == 2048].copy()
    pooled = float(final.iloc[0].vector_power)
    final["pooled_power"] = pooled
    final["partition_gap"] = pooled - final.vector_power
    final["aggregation_gap"] = final.vector_power - final.sum_power
    final["cap_fraction_recovered"] = (
        final.capped_power - final.sum_power
    ) / final.aggregation_gap.replace(0, np.nan)
    final["nonprivate_power"] = float(norm.cdf(0.2 * np.sqrt(200) - norm.ppf(0.95)))
    csv("partition_power", final)
    assert abs(final.iloc[0].sum_power - pooled) < 1e-9
    assert np.min(final.vector_power - final.sum_power) > -1e-6
    rows = []
    P = release(200, huber_k(50), 0.5, 0, 2048).fisher()
    L = 200 * float(efficacy(huber_k(50), 50))
    for m in MS:
        n = 200 // m
        k = huber_k(n * 0.25)
        f = m * release(n, k, 0.5, 0, 2048).fisher()
        l = 200 * float(efficacy(k, n * 0.25))
        rows.append(
            {
                "m": m,
                "n": n,
                "q": n * 0.25,
                "k": k,
                "score_Fisher": f,
                "linear_efficacy": l,
                "Fisher_retention": f / P,
                "linear_retention": l / L,
                "normal_Laplace_Fisher": m * normal_laplace_fisher(n, k, 0.5),
            }
        )
    fish = csv("testing_information", rows)
    rows = []
    for q in np.geomspace(0.3, 300, 220):
        k = huber_k(float(q))
        rows.append(
            {
                "q": q,
                "k_star": k,
                "eta": 8 / (8 + q),
                "m_at_N200_eps05": 50 / q,
                "E_star": float(efficacy(k, q)),
                "A_at_optimum": 2 * ndtr(k) - 1,
            }
        )
    csv("huber_correspondence", rows)
    rel = release(4, huber_k(1), 0.5, 0.1, 2048)
    x = np.linspace(-3, 3, 601)
    ell = rel.llr(x * 4)
    ellmax = float(rel.llr(4))
    csv(
        "release_likelihood",
        {
            "released_over_bound": x,
            "llr": ell,
            "normalized_llr": ell / ellmax,
            "capped_linear": np.clip(x, -1, 1),
            "raw_linear": x,
        },
    )
    grid = np.unique(np.r_[np.geomspace(0.004, 2, 95), huber_k(1), 0.2])
    rows = []
    for k in grid:
        r = release(4, float(k), 0.5, 0.1, 1024)
        rows.append(
            {
                "k": k,
                "vector_power": vector_power(r, 50, 16384)["power"],
                "Fisher": 50 * release(4, float(k), 0.5, 0, 1024).fisher(),
                "linear_efficacy": 200 * float(efficacy(k, 1)),
            }
        )
    kd = csv("record_clip_tuning", rows)
    j = int(kd.vector_power.values.argmax())
    lo = grid[max(0, j - 1)]
    hi = grid[min(len(grid) - 1, j + 1)]
    opt = minimize_scalar(
        lambda k: (
            -vector_power(release(4, float(k), 0.5, 0.1, 1024), 50, 16384)["power"]
        ),
        bounds=(lo, hi),
        method="bounded",
        options={"xatol": 1e-5},
    )
    fo = minimize_scalar(
        lambda k: -release(4, float(k), 0.5, 0, 2048).fisher(),
        bounds=(0.004, 2),
        method="bounded",
        options={"xatol": 1e-5},
    )
    tuned = vector_power(release(4, float(opt.x), 0.5, 0.1, 2048), 50, 32768)
    divs = np.array([m for m in range(1, 1001) if 1000 % m == 0])
    rows = []
    for eps in [0.005, 0.05, 0.5]:
        Ip = 1 / float(var(1000, eps))
        for m in divs:
            Is = m / float(var(1000 / m, eps))
            rows.append(
                {
                    "N": 1000,
                    "m": m,
                    "n": 1000 // m,
                    "epsilon": eps,
                    "I_pool": Ip,
                    "I_separate": Is,
                    "retention": Is / Ip,
                    "concentration": 1 / m,
                    "pool_sampling_to_privacy_variance": 1000 * eps**2 / 8,
                }
            )
    csv("balanced_mean_information", rows)
    rows = []
    for j in range(100):
        ns = np.r_[100 + 9 * j, np.repeat(100 - j, 9)]
        H = float(np.sum((ns / 1000) ** 2))
        for eps in [0.005, 0.05, 0.5]:
            Ip = 1 / float(var(1000, eps))
            Is = float(np.sum(1 / var(ns, eps)))
            rows.append(
                {
                    "j": j,
                    "N": 1000,
                    "m": 10,
                    "n_large": int(ns[0]),
                    "n_small": int(ns[1]),
                    "epsilon": eps,
                    "concentration": H,
                    "retention": Is / Ip,
                }
            )
    csv("unbalanced_mean_information", rows)
    rows = []
    for m in divs:
        rows.append(
            {
                "m": m,
                "N": 1000,
                "epsilon": 0.5,
                "record_separate": 0.25 / 1000 + 2 * m / (1000**2 * 0.5**2),
                "record_pooled": 0.25 / 1000 + 2 / (1000**2 * 0.5**2),
                "holder_separate": 0.25 / 1000 + 2 / (m * 0.5**2),
                "holder_pooled_same_partition": 0.25 / 1000 + 2 / (m * m * 0.5**2),
                "nonprivate": 0.25 / 1000,
                "constant_half": 0.25,
            }
        )
    csv("partition_risk", rows)
    v = var(BASE_N, BASE_EPS)
    I = float(np.sum(1 / v))
    S = float(v.sum())
    Q = float(np.sum(BASE_N**2 * v))
    N = int(BASE_N.sum())
    m = len(v)
    ns = np.unique(np.rint(np.geomspace(10, 1000, 121)).astype(int))
    es = np.geomspace(0.005, 2, 121)
    rows = []
    front = []
    for n0 in ns:
        bound = S * (2 * m + 1) / m**2
        ep_eq = (
            np.sqrt(2 / (n0 * n0 * (bound - 0.25 / n0)))
            if bound > 0.25 / n0
            else np.nan
        )
        den = Q * ((N + n0) ** 2 - N**2) / N**2 - 0.25 * n0
        ep_sz = np.sqrt(2 / den) if den > 0 else np.nan
        front.append(
            {"n0": n0, "equal_budget_boundary": ep_eq, "sample_budget_boundary": ep_sz}
        )
        for e0 in es:
            v0 = float(var(n0, e0))
            old_eq = S / m**2
            new_eq = (S + v0) / (m + 1) ** 2
            old_sz = Q / N**2
            new_sz = (Q + n0 * n0 * v0) / (N + n0) ** 2
            rows.append(
                {
                    "n0": n0,
                    "epsilon0": e0,
                    "optimal_relative_change": I / (I + 1 / v0) - 1,
                    "equal_relative_change": new_eq / old_eq - 1,
                    "sample_relative_change": new_sz / old_sz - 1,
                }
            )
    csv("joining", rows)
    csv("joining_frontiers", front)
    csv(
        "base_configuration",
        {
            "i": np.arange(1, m + 1),
            "n_i": BASE_N,
            "epsilon_i": BASE_EPS,
            "variance": v,
            "optimal_weight": (1 / v) / I,
            "sample_weight": BASE_N / N,
            "equal_weight": np.repeat(1 / m, m),
        },
    )
    rows = []
    g = float(np.exp(np.mean(np.log(BASE_EPS))))
    for h in np.linspace(0, 1, 101):
        ep = g * (BASE_EPS / g) ** h
        vv = var(BASE_N, ep)
        R = 1 / np.sum(1 / vv)
        rows.append(
            {
                "h": h,
                "optimal_risk": R,
                "sample_ratio": np.sum((BASE_N / N) ** 2 * vv) / R,
                "equal_ratio": np.mean(vv) / m / R,
            }
        )
    csv("heterogeneous_weighting", rows)
    rng = np.random.default_rng(SEED + 800)
    rows = []
    summary = []
    for rho in [-0.8, 0, 0.8]:
        ratios = []
        for rep in range(500):
            z = rng.normal(size=20)
            w = rng.normal(size=20)
            n = np.rint(10 * 100 ** ndtr(z)).astype(int)
            e = 0.01 * 200 ** ndtr(rho * z + np.sqrt(1 - rho * rho) * w)
            vv = var(n, e)
            R = 1 / np.sum(1 / vv)
            rs = float(np.sum((n / n.sum()) ** 2 * vv) / R)
            re = float(np.sum(vv) / 400 / R)
            ratios.append((rs, re))
            for i in range(20):
                rows.append(
                    {
                        "rho": rho,
                        "rep": rep,
                        "i": i + 1,
                        "n": n[i],
                        "epsilon": e[i],
                        "sample_ratio": rs,
                        "equal_ratio": re,
                    }
                )
        ar = np.array(ratios)
        for j, method in enumerate(["sample", "equal"]):
            summary.append(
                {
                    "rho": rho,
                    "method": method,
                    "median": np.median(ar[:, j]),
                    "q10": np.quantile(ar[:, j], 0.1),
                    "q90": np.quantile(ar[:, j], 0.9),
                }
            )
    csv("random_configurations", rows)
    csv("random_configuration_summary", summary)
    rows = []
    for q in np.geomspace(0.1, 1000, 150):
        for n in [25, 100, 400]:
            ep = np.sqrt(q / n)
            star = float(efficacy(huber_k(float(q)), q))
            rows.append(
                {
                    "n": n,
                    "q": q,
                    "epsilon": ep,
                    "delta": 0.4,
                    "fixed_small": float(efficacy(0.05 / 0.4, q)) / star,
                    "fixed_large": float(efficacy(0.4 / 0.4, q)) / star,
                    "canonne_clamp": float(efficacy(ep / 0.4, q)) / star,
                }
            )
    csv("relative_efficacy", rows)
    outcomes = np.array(list(itertools.product([0, 1], repeat=10)))

    def np_power(p0, p1):
        order = np.argsort(-(np.log(p1) - np.log(p0)))
        a = p0[order]
        b = p1[order]
        cum = np.cumsum(a)
        j = np.searchsorted(cum, 0.05)
        prev = cum[j - 1] if j else 0
        return float(b[:j].sum() + (0.05 - prev) / a[j] * b[j])

    rows = []
    for j in range(66):
        h = j / 65
        ns0 = np.r_[[115 + j] * 5, [115 - j] * 5]
        es0 = np.r_[[0.4 * 2**h] * 5, [0.4 * 2 ** (-h)] * 5]
        a = expit(es0)
        p0 = 1 - a + (2 * a - 1) * 0.1
        p1 = 1 - a + (2 * a - 1) * ndtr(0.32 * np.sqrt(ns0) - norm.ppf(0.9))
        f0 = np.prod(np.where(outcomes, p0, 1 - p0), axis=1)
        f1 = np.prod(np.where(outcomes, p1, 1 - p1), axis=1)
        c = outcomes.sum(1)
        c0 = np.array([f0[c == i].sum() for i in range(11)])
        c1 = np.array([f1[c == i].sum() for i in range(11)])
        pv = np_power(f0, f1)
        pc = np_power(c0, c1)
        rows.append(
            {
                "h": h,
                "j": j,
                "n_high": 115 + j,
                "n_low": 115 - j,
                "epsilon_high": es0[0],
                "epsilon_low": es0[-1],
                "vector_power": pv,
                "count_power": pc,
                "gap": pv - pc,
            }
        )
    csv("binary_comparison", rows)
    low = allp[allp.M == 1024].set_index("m")
    hi = allp[allp.M == 2048].set_index("m")
    errs = {
        c: float(np.max(np.abs(hi[c] - low[c])))
        for c in ["vector_power", "sum_power", "capped_power"]
    }
    last = final.iloc[-1]
    result = {
        "N_testing": 200,
        "epsilon_testing": 0.5,
        "Delta_testing": 0.2,
        "pooled_power": pooled,
        "nonprivate_power": float(final.iloc[0].nonprivate_power),
        "m50_vector": float(last.vector_power),
        "m50_sum": float(last.sum_power),
        "m50_capped": float(last.capped_power),
        "m50_cap_fraction_recovered": float(last.cap_fraction_recovered),
        "m50_linear_retention": float(fish.iloc[-1].linear_retention),
        "m50_Fisher_retention": float(fish.iloc[-1].Fisher_retention),
        "m50_normal_Laplace_Fisher_retention": float(
            fish.iloc[-1].normal_Laplace_Fisher / fish.iloc[0].normal_Laplace_Fisher
        ),
        "m50_k_linear": huber_k(1),
        "m50_k_Fisher_tuned": float(fo.x),
        "m50_k_power_tuned": float(opt.x),
        "m50_power_tuned": float(tuned["power"]),
        "maximum_power_refinement_change": errs,
        "maximum_discrete_size_residual": float(
            np.max(np.abs(final.vector_size_discrete - 0.05))
        ),
        "base_N": N,
        "base_n": BASE_N.tolist(),
        "base_epsilon": BASE_EPS.tolist(),
        "base_risk": 1 / I,
        "base_sample_ratio": float(Q / N**2 * I),
        "base_equal_ratio": float(S / m**2 * I),
    }
    (DATA / "results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


def monte_carlo(R=1000000):
    df = pd.read_csv(DATA / "partition_power.csv").set_index("m")
    ms = [10, 20, 25, 50]
    models = {m: release(200 // m, float(df.loc[m, "k"]), 0.5, 0.1, 2048) for m in ms}
    rng = np.random.default_rng(SEED + 1000)
    rows = []
    batch = 2500
    for state, mu in [("H0", -0.1), ("H1", 0.1)]:
        counts = {(m, method): 0 for m in ms for method in ["vector", "sum", "capped"]}
        for start in range(0, R, batch):
            b = min(batch, R - start)
            x = rng.normal(mu, 1, (b, 200))
            for m in ms:
                n = 200 // m
                k = float(df.loc[m, "k"])
                y = np.clip(x / k, -1, 1).reshape(b, m, n).sum(2)
                y += rng.laplace(0, 4, (b, m))
                vals = {
                    "sum": y.sum(1),
                    "capped": np.clip(y, -n, n).sum(1),
                    "vector": models[m].llr(y).sum(1),
                }
                for method, s in vals.items():
                    counts[m, method] += int(
                        np.count_nonzero(s > df.loc[m, method + "_threshold"])
                    )
        for (m, method), count in counts.items():
            p = count / R
            se = np.sqrt(p * (1 - p) / R)
            target = 0.05 if state == "H0" else float(df.loc[m, method + "_power"])
            rows.append(
                {
                    "m": m,
                    "hypothesis": state,
                    "method": method,
                    "R": R,
                    "rejects": count,
                    "estimate": p,
                    "SE": se,
                    "lower95": p - 1.96 * se,
                    "upper95": p + 1.96 * se,
                    "numerical_probability": target,
                    "standardized_difference": (p - target) / se,
                    "seed": SEED + 1000,
                }
            )
        print("Raw-data simulation complete:", state, R, flush=True)
    csv("monte_carlo", rows)
    ns = BASE_N
    ep = BASE_EPS
    v = var(ns, ep)
    ws = {
        "optimal": (1 / v) / (1 / v).sum(),
        "sample": ns / ns.sum(),
        "equal": np.repeat(0.1, 10),
    }
    sums = {s: [0.0, 0.0, 0] for s in ws}
    rng = np.random.default_rng(SEED + 2000)
    for start in range(0, 200000, 5000):
        z = rng.binomial(ns, 0.5, (5000, len(ns))) / ns + rng.laplace(
            size=(5000, len(ns))
        ) / (ns * ep)
        for method, w in ws.items():
            loss = (z @ w - 0.5) ** 2
            sums[method][0] += float(loss.sum())
            sums[method][1] += float((loss**2).sum())
            sums[method][2] += len(loss)
    out = []
    for method, (s, s2, r) in sums.items():
        avg = s / r
        se = np.sqrt((s2 / r - avg * avg) / (r - 1))
        exact = float(np.sum(ws[method] ** 2 * v))
        out.append(
            {"method": method, "exact_MSE": exact, "MC_MSE": avg, "SE": se, "R": r}
        )
    csv("estimation_monte_carlo", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mc", action="store_true")
    parser.add_argument("--draws", type=int, default=1000000)
    args = parser.parse_args()
    DATA.mkdir(exist_ok=True)
    t = time.time()
    deterministic()
    if args.mc:
        monte_carlo(args.draws)
    print("Seconds", time.time() - t, flush=True)
