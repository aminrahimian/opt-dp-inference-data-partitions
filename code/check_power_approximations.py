#!/usr/bin/env python3
"""Evaluate local-power formulas at the finite designs used in Figure 1.

This is a numerical comparison, not a uniform finite-sample error bound.
Fisher information is evaluated at reference location zero and refined twice.
"""

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import erf
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "code/backend"))
from numerics import huber_k, release


@lru_cache(None)
def information(n: int, e: float, M: int) -> float:
    return release(n, huber_k(n * e * e), e, 0, M).fisher()


def criterion(n: int, e: float) -> float:
    return n * erf(huber_k(n * e * e) / np.sqrt(2))


def main():
    rows = []
    bal = pd.read_csv(DATA / "multicenter_power.csv")
    het = pd.read_csv(DATA / "heterogeneous_testing_power.csv").query("path=='size'")
    designs = []
    for _, r in bal.iterrows():
        n = int(r["n"])
        m = int(r["m"])
        designs.append(
            ("balanced", m, [(n, 0.5, m)], float(r.vector_power), float(r.sum_power))
        )
    for _, r in het.iterrows():
        designs.append(
            (
                "unequal",
                int(r.n_large),
                [(int(r.n_large), 0.5, 5), (int(r.n_small), 0.5, 5)],
                float(r.lr_power),
                float(r.sum_power),
            )
        )
    for path, x, groups, lp, sp in designs:
        J = sum(c * criterion(n, e) for n, e, c in groups)
        Ilow = sum(c * information(n, e, 2048) for n, e, c in groups)
        I = sum(c * information(n, e, 4096) for n, e, c in groups)
        approxL = norm.cdf(0.2 * np.sqrt(I) - norm.ppf(0.95))
        approxS = norm.cdf(0.2 * np.sqrt(J) - norm.ppf(0.95))
        rows.append(
            dict(
                path=path,
                x=x,
                J=J,
                I=I,
                I_to_J=I / J,
                information_refinement=abs(I - Ilow),
                lr_power=lp,
                sum_power=sp,
                lr_approx=approxL,
                sum_approx=approxS,
                lr_abs_error=abs(lp - approxL),
                sum_abs_error=abs(sp - approxS),
            )
        )
    out = pd.DataFrame(rows)
    out.to_csv(DATA / "finite_power_approximations.csv", index=False)
    summary = {}
    for path, g in out.groupby("path"):
        summary[path] = {
            c: float(g[c].max())
            for c in ["lr_abs_error", "sum_abs_error", "information_refinement"]
        }
    summary["I_over_J_central"] = float(
        out.query("path=='balanced' and x==1").iloc[0].I_to_J
    )
    summary["I_over_J_local"] = float(
        out.query("path=='balanced' and x==200").iloc[0].I_to_J
    )
    ct = pd.read_csv(DATA / "clipping_power_comparisons.csv").pivot(
        index=["epsilon", "m"], columns="choice", values="power"
    )
    summary["fixed_c_005_exceeds_rule_count"] = int(
        (ct.fixed_c_005 > ct.efficacy_rule + 1e-10).sum()
    )
    summary["threshold_design_count"] = len(ct)
    pr = bal[bal.m == 50].iloc[0]
    summary["m50_clipped_gap_fraction"] = float(
        (pr.capped_power - pr.sum_power) / (pr.vector_power - pr.sum_power)
    )
    summary["m50_powers"] = {
        k: float(pr[k]) for k in ["vector_power", "sum_power", "capped_power"]
    }
    (DATA / "power_approximation_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
