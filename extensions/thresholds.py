"""Compare numerical Fisher, finite-sample LRT, and local linear clipping choices."""

from pathlib import Path

import numpy as np
import pandas as pd
from dp_engine import kstar, lrt_power, make_release, rho
from scipy.optimize import minimize_scalar


def fisher_center(n, k, eps, M=2048):
    """Information for one center about a location shift at zero (k held fixed)."""
    return make_release(n, k, eps, 0.0, M).fisher()


def power(n, m, k, eps, M=2048, Q=32768):
    r0 = make_release(n, k, eps, -0.1, M, deriv=False)
    r1 = make_release(n, k, eps, 0.1, M, deriv=False)
    span = 2 * (np.log(r1.f[-1]) - np.log(r0.f[-1]))
    return lrt_power([(r0, r1, m)], span / Q)["power"]


def search(fun, ks, tol):
    """Bracket by a log grid, then refine inside the adjacent grid points."""
    grid = np.geomspace(ks / 4, max(8 * ks, 3.0), 24)
    j = int(np.argmax([fun(g) for g in grid]))
    if j in (0, len(grid) - 1):
        raise RuntimeError("Clipping optimum at search boundary")
    a, b = grid[j - 1], grid[j + 1]
    res = minimize_scalar(
        lambda x: -fun(x), bounds=(a, b), method="bounded", options={"xatol": tol * a}
    )
    if not res.success:
        raise RuntimeError(res.message)
    return res.x


def compare(n, m, eps):
    ks = kstar(n * eps**2)
    # Delta=.2 and fixed c=.05 give k_fixed=.25 in the normalized units.
    k0 = 0.25
    kf = search(lambda k: fisher_center(n, k, eps, 1024), ks, 1e-4)
    kp = search(lambda k: power(n, m, k, eps, 1024, 16384), ks, 2e-4)
    Is, I0, If = [m * fisher_center(n, k, eps) for k in (ks, k0, kf)]
    Ps, P0, Pf, Pp = [power(n, m, k, eps) for k in (ks, k0, kf, kp)]
    return dict(
        eps=eps,
        m=m,
        n=n,
        q=n * eps**2,
        k_linear=ks,
        k_fixed=k0,
        k_fisher=kf,
        k_power=kp,
        I_linear=Is,
        I_fixed=I0,
        I_fisher=If,
        information_retained=Is / If,
        power_linear_k=Ps,
        power_fixed_k=P0,
        power_fisher_k=Pf,
        power_best_k=Pp,
        gain_pp=100 * (Pp - Ps),
        rank_agrees=np.sign(I0 - Is) == np.sign(P0 - Ps),
    )


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "results"
    out.mkdir(exist_ok=True)
    grid = np.array([0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 50])
    pd.DataFrame(
        {
            "q": grid,
            "relative_linear_efficacy_sign": [
                2 / np.pi / (1 + 8 / q) / rho(q) for q in grid
            ],
        }
    ).to_csv(out / "sign.csv", index=False)
    df = pd.DataFrame(
        [compare(200 // m, m, e) for e in (0.25, 0.5, 1.0) for m in (1, 5, 10, 20, 50)]
    )
    print(df.to_string(index=False))
    df.to_csv(out / "thresholds.csv", index=False)
