#!/usr/bin/env python3
"""Reproduce algebraic checks and deterministic numerical tables.

Requires Python 3.10+, NumPy and SciPy. Run from any working directory.
Numerical checks are diagnostics, not proofs. Finite-separation power curves are checked separately by
check_power_approximations.py. All permutation checks use the recorded seed.
"""

from __future__ import annotations

import csv
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import erf, ndtr

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
VALID = ROOT / "validation"
DATA.mkdir(parents=True, exist_ok=True)
VALID.mkdir(parents=True, exist_ok=True)
PHI0 = 1.0 / math.sqrt(2.0 * math.pi)


def phi(x: float) -> float:
    return PHI0 * math.exp(-x * x / 2)


def A(k: float) -> float:
    return float(erf(k / math.sqrt(2)))


def B(k: float) -> float:
    # Integrating the Taylor series avoids cancellation between A and 2*k*phi.
    if k < 0.02:
        return (
            k * k
            - (4 / 3) * PHI0 * k**3
            + (2 / 15) * PHI0 * k**5
            - PHI0 * k**7 / 70
            + PHI0 * k**9 / 756
        )
    return A(k) - 2 * k * phi(k) + 2 * k * k * float(ndtr(-k))


def root(q: float) -> float:
    if not math.isfinite(q) or q <= 0:
        raise ValueError("q must be finite and strictly positive")
    lo = max(1e-300, q * PHI0 / 16)
    lo = min(lo, 0.05)
    hi = 1.0

    def g(k: float) -> float:
        return 2 * phi(k) / k - 2 * float(ndtr(-k)) - 8 / q

    while g(hi) > 0:
        hi *= 2
    return brentq(g, lo, hi, xtol=1e-15, rtol=1e-13)


def rho(q: float) -> float:
    return A(root(q))


def fisher_one(eps: float) -> tuple[float, float, float, float]:
    """n=1; continuous interior quadrature and exact exponential tail integrals.

    V = clip(X,-k,k)/b + Lap(1), b=2k/eps; score differentiates
    Gaussian location at 0 with k,b held fixed. Both clipping atoms retained.
    """
    k = root(eps * eps)
    b = 2 * k / eps
    a = eps / 2
    tail = float(ndtr(-k))

    def density_derivative(v: float) -> tuple[float, float]:
        points = [b * v] if -k < b * v < k else None
        fcore = quad(
            lambda x: phi(x) * math.exp(-abs(v - x / b)),
            -k,
            k,
            points=points,
            epsabs=2e-13,
            epsrel=2e-12,
            limit=120,
        )[0]
        dcore = quad(
            lambda x: x * phi(x) * math.exp(-abs(v - x / b)),
            -k,
            k,
            points=points,
            epsabs=2e-13,
            epsrel=2e-12,
            limit=120,
        )[0]
        left, right = math.exp(-abs(v + a)), math.exp(-abs(v - a))
        f = 0.5 * (tail * (left + right) + fcore)
        d = 0.5 * (phi(k) * (right - left) + dcore)
        return f, d

    icore, err = quad(
        lambda v: (lambda fd: fd[1] ** 2 / fd[0])(density_derivative(v)),
        -a,
        a,
        epsabs=2e-13,
        epsrel=2e-11,
        limit=120,
    )
    m0 = (
        2 * tail * math.cosh(a)
        + quad(lambda x: phi(x) * math.exp(x / b), -k, k, epsabs=2e-13, epsrel=2e-12)[0]
    )
    m1 = (
        2 * phi(k) * math.sinh(a)
        + quad(
            lambda x: x * phi(x) * math.exp(x / b), -k, k, epsabs=2e-13, epsrel=2e-12
        )[0]
    )
    itail = math.exp(-a) * m1 * m1 / m0
    return k, icore + itail, rho(eps * eps), err


def risk_row(name: str, n: np.ndarray, eps: np.ndarray) -> dict[str, float | str]:
    v = 1 / (4 * n) + 2 / (n * n * eps * eps)
    rs = 1 / np.sum(1 / v)
    wsize = n / n.sum()
    wequal = np.ones(len(n)) / len(n)
    u = np.minimum(n, n * n * eps * eps)
    u8 = np.minimum(n, n * n * eps * eps / 8)
    vals = {
        "optimal": rs,
        "sample_size": np.sum(v * wsize * wsize),
        "equal": np.sum(v * wequal * wequal),
        "min": np.sum(v * (u / u.sum()) ** 2),
        "scaled_min": np.sum(v * (u8 / u8.sum()) ** 2),
    }
    row: dict[str, float | str] = {"assignment": name}
    for key, val in vals.items():
        row[key + "_mse"] = float(val)
        row[key + "_ratio"] = float(val / rs)
    return row


def write_csv(name: str, rows: list[dict]) -> None:
    with (DATA / name).open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def main() -> None:
    rng = np.random.default_rng(20261004)
    checks = {}
    qgrid = np.logspace(-4, 5, 151)
    rows = []
    max_resid = 0.0
    for q in qgrid:
        k = root(float(q))
        p = A(k)
        bb = B(k)
        max_resid = max(max_resid, abs(bb + 8 * k * k / q - p))
        assert q / (4 * math.pi * (1 + q / 8)) <= p + 2e-12
        assert p <= min(1, q / (4 * math.pi)) + 2e-12
        assert p >= rho(1) * min(1, q) - 2e-12
        rows.append(
            {
                "q": float(q),
                "k_star": k,
                "rho": p,
                "B": bb,
                "rho_prime": 8 * k * k / q**2,
                "derivative_rho_over_q": -bb / q**2,
            }
        )
    write_csv("clipping_identities.csv", rows)
    checks["root_value_identity_max_abs_error"] = max_resid
    checks["sharp_constant_rho_one"] = rho(1)
    assert max_resid < 1e-10
    # Independent centered finite differences at moderate q.
    rel = []
    for q in (0.05, 0.25, 0.5, 1.0, 3.0, 40.0, 200.0):
        h = q * 2e-4
        fun = lambda x: rho(x) / x
        fd = (-fun(q + 2 * h) + 8 * fun(q + h) - 8 * fun(q - h) + fun(q - 2 * h)) / (
            12 * h
        )
        exact = -B(root(q)) / q**2
        rel.append(abs(fd - exact) / abs(exact))
    checks["rho_over_q_derivative_max_relative_difference"] = max(rel)
    assert max(rel) < 2e-7
    # Bounds for arbitrary size proportions and common budgets.
    max_h_violation = 0.0
    for _ in range(400):
        m = int(rng.integers(2, 15))
        p = rng.dirichlet(np.ones(m))
        q = float(10 ** rng.uniform(-3, 3))
        H = float(p @ p)
        re = (1 + q / 8) * np.sum(p * p / (1 + p * q / 8))
        rl = sum(pi * rho(float(pi * q)) / rho(q) for pi in p)
        upper = min(1, (1 + q / 8) * H)
        max_h_violation = max(max_h_violation, H - re, H - rl, re - upper, rl - upper)
        assert min(re, rl) >= H - 2e-10 and max(re, rl) <= upper + 2e-10
    checks["relative_bound_cases"] = 400
    checks["relative_bounds_largest_violation"] = max_h_violation
    # Size and budget comparisons.
    for _ in range(250):
        x, y = sorted(rng.uniform(0.5, 400, 2))
        r1, r2 = sorted(10 ** rng.uniform(-4, 1, 2))
        for f in (
            lambda n, r: n * rho(n * r),
            lambda n, r: 4 * n * n * r / (n * r + 8),
        ):
            assert f(x + y, r1) > f(x, r1) + f(y, r1) - 1e-9
            assert f(y, r2) + f(x, r1) >= f(y, r1) + f(x, r2) - 1e-9
    checks["splitting_and_budget_swap_cases"] = 250
    n = np.array([30, 45, 70, 100, 150, 220, 320, 450, 650, 900], float)
    eps = np.array([1.5, 1, 0.7, 0.4, 0.2, 0.1, 0.05, 0.025, 0.015, 0.008])
    opp = risk_row("opposite_order", n, eps)
    same = risk_row("same_order", n, eps[::-1])
    write_csv("matched_orderings.csv", [opp, same])
    assert abs(opp["sample_size_mse"] - same["sample_size_mse"]) < 1e-16
    checks["matched_orderings"] = [opp, same]
    checks["optimal_mse_improvement_factor"] = opp["optimal_mse"] / same["optimal_mse"]
    # Save each sampled permutation for the budget-assignment check.
    perms = []
    for a in range(20000):
        perm = rng.permutation(10)
        ep = eps[perm]
        row = risk_row("random", n, ep)
        perms.append(
            {
                "draw": a,
                "permutation": " ".join(str(int(i) + 1) for i in perm),
                "optimal_mse": row["optimal_mse"],
                "sample_size_ratio": row["sample_size_ratio"],
            }
        )
        assert (
            opp["sample_size_ratio"] - 1e-10
            <= row["sample_size_ratio"]
            <= same["sample_size_ratio"] + 1e-10
        )
        assert 1 - 1e-12 <= row["scaled_min_ratio"] <= 9 / 8 + 1e-12
    write_csv("random_budget_assignments.csv", perms)
    checks["random_matchings"] = {
        "seed": 20261004,
        "draws": 20000,
        "min_ratio": min(x["sample_size_ratio"] for x in perms),
        "max_ratio": max(x["sample_size_ratio"] for x in perms),
    }
    info = []
    for e in (0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01):
        k, I, J, err = fisher_one(e)
        info.append(
            {
                "epsilon": e,
                "n": 1,
                "k_star": k,
                "fisher_information": I,
                "linear_efficacy": J,
                "FI_over_efficacy": I / J,
                "relative_linear_efficiency": J / I,
                "quad_core_error_estimate": err,
                "FI_over_leading_term": I / (e * e / (2 * math.pi)),
            }
        )
        assert I > J and abs(I / (e * e / (2 * math.pi)) - 1) < 0.3
    write_csv("local_endpoint_information.csv", info)
    checks["local_endpoint_epsilon_half"] = info[0]
    assert abs(info[0]["fisher_information"] - 0.0332451) < 2e-7
    assert abs(info[-1]["FI_over_efficacy"] - 2) < 0.01
    # Huber density integrals and score information, independently integrated.
    huber = []
    for q in (0.25, 1, 5, 50):
        k = root(q)
        eta = 8 / (8 + q)
        mass = (1 - eta) * (quad(phi, -k, k, epsabs=1e-13)[0] + 2 * phi(k) / k)
        inf = (1 - eta) * (
            quad(lambda z: z * z * phi(z), -k, k, epsabs=1e-13)[0] + 2 * k * phi(k)
        )
        huber.append(
            {
                "q": q,
                "eta": eta,
                "mass": mass,
                "huber_FI": inf,
                "rho_from_FI": inf / (1 - eta),
                "rho": rho(q),
            }
        )
        assert abs(mass - 1) < 1e-11 and abs(inf / (1 - eta) - rho(q)) < 1e-11
    write_csv("huber_values.csv", huber)
    checks["huber_value_cases"] = len(huber)
    # Whole-center and joining boundary arithmetic.
    v = 1 / (4 * n) + 2 / (n * n * eps * eps)
    for _ in range(200):
        n0 = float(rng.integers(1, 2000))
        e0 = float(10 ** rng.uniform(-3, 1))
        v0 = 1 / (4 * n0) + 2 / (n0 * n0 * e0 * e0)
        eqold = v.sum() / len(n) ** 2
        eqnew = (v.sum() + v0) / (len(n) + 1) ** 2
        assert (eqnew > eqold) == (v0 > v.sum() * (2 * len(n) + 1) / len(n) ** 2)
        Q = np.sum(n * n * v)
        old = Q / n.sum() ** 2
        new = (Q + n0 * n0 * v0) / (n.sum() + n0) ** 2
        assert (new > old) == (
            n0 * n0 * v0 > Q * ((n.sum() + n0) ** 2 - n.sum() ** 2) / n.sum() ** 2
        )
    checks["joining_boundary_cases"] = 200
    checks["status"] = "PASS"
    checks["software"] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }
    checks["limitations"] = [
        "Numerical identities are checks, not proofs.",
        "LAN and strict-power claims are justified by written proofs, not these numerical checks.",
        "This script does not recompute finite-separation power curves or Monte Carlo tables.",
        "All random assignments use the recorded seed.",
    ]
    (VALID / "verification_results.json").write_text(
        json.dumps(checks, indent=2), encoding="utf-8"
    )
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Verification failed: {exc}", file=sys.stderr)
        raise
