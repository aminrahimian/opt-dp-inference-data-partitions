"""Bernoulli estimation under independent releases and one pooled release.

The randomness here is for scientific simulations on public designs.
See README.md for the assumptions, dataset attribution and reproduction commands.
"""

import argparse
import csv
import io
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
BASE_N = np.array([30, 45, 70, 100, 150, 220, 320, 450, 650, 900])
BASE_EPS = np.array([1.5, 1, 0.7, 0.4, 0.2, 0.1, 0.05, 0.025, 0.015, 0.008])
THETA = [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
UCI_URL = "https://archive.ics.uci.edu/static/public/45/heart+disease.zip"
SEED = 20261124


def design(n, eps):
    """Return a vector of public sizes and a matching vector of budgets."""
    n = np.asarray(n, dtype=float)
    eps = np.broadcast_to(np.asarray(eps, dtype=float), n.shape)
    if (
        n.ndim != 1
        or n.size == 0
        or not np.isfinite(n).all()
        or (n < 1).any()
        or (n != np.floor(n)).any()
        or not np.isfinite(eps).all()
        or (eps <= 0).any()
    ):
        raise ValueError(
            "Require positive integer center sizes and positive finite budgets"
        )
    return n.astype(int), eps


def budgets(h):
    """Figure 3(b), with h=0 common budgets and h=1 the base design."""
    g = np.exp(np.mean(np.log(BASE_EPS)))
    return g * (BASE_EPS / g) ** h


def weights(n, eps):
    """All five fixed weighting rules, in the same order throughout."""
    n, eps = design(n, eps)
    v = 0.25 / n + 2 / (n * eps) ** 2
    scores = {
        "inverse_variance": 1 / v,
        "scaled_minimum": np.minimum(n, (n * eps) ** 2 / 8),
        "minimum": np.minimum(n, (n * eps) ** 2),
        "sample_size": n,
        "equal": np.ones(len(n)),
    }
    return {name: u / u.sum() for name, u in scores.items()}


def raw_mse(n, eps, w, theta=0.5):
    """Unprojected linear risk at the common mean theta."""
    n, eps = design(n, eps)
    w = np.asarray(w, dtype=float)
    if w.shape != n.shape or not np.isclose(w.sum(), 1) or not 0 <= theta <= 1:
        raise ValueError("Use one weight per center, sum one, and theta in [0,1]")
    return np.sum(w**2 * (theta * (1 - theta) / n + 2 / (n * eps) ** 2))


def pooled(n, eps):
    """Optimal center weights, Laplace scale and worst-case MSE of a joint release."""
    n, eps = design(n, eps)
    # The threshold b solves sum n_i eps_i (b - eps_i)_+ = 8.
    order = np.argsort(eps)
    e, sizes = eps[order], n[order]
    candidates = (8 + np.cumsum(sizes * e**2)) / np.cumsum(sizes * e)
    b = candidates.min()
    scores = n * np.minimum(eps, b)
    scale = 1 / scores.sum()
    w = scores * scale
    risk = np.sum(w**2 / (4 * n)) + 2 * scale**2
    np.testing.assert_allclose(np.max(w / (n * eps)), scale)
    np.testing.assert_allclose(risk, b * scale / 4)
    return w, scale, risk


def assignments():
    for name, e in [("opposite", BASE_EPS), ("same", BASE_EPS[::-1])]:
        n = BASE_N
        separate = raw_mse(n, e, weights(n, e)["inverse_variance"])
        _, scale, joint = pooled(n, e)
        yield dict(
            assignment=name,
            separate_mse=separate,
            pooled_mse=joint,
            pooled_scale=scale,
            ratio=separate / joint,
        )


def verify_counts(rows):
    """Read the four specified files in memory, never extract person-level data."""
    with urlopen(UCI_URL, timeout=30) as response:
        archive = io.BytesIO(response.read())
    with ZipFile(archive) as z:
        for row in rows:
            lines = z.read(row["member"]).decode("ascii").splitlines()
            labels = [float(line.split(",")[-1]) for line in lines if line.strip()]
            if not set(labels) <= {0, 1, 2, 3, 4}:
                raise ValueError("Unknown label in " + row["member"])
            observed = (len(labels), sum(y > 0 for y in labels))
            if observed != (int(row["n"]), int(row["positive"])):
                raise ValueError("Count mismatch for " + row["member"])
    print("Verified all four Heart Disease cohort counts against UCI.")


def heart(verify=False):
    with (HERE / "heart_counts.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if verify:
        verify_counts(rows)
    n = np.array([int(r["n"]) for r in rows])
    y = np.array([int(r["positive"]) for r in rows])
    target, eps = y.sum() / n.sum(), 0.1
    for name, w in weights(n, eps).items():
        bias = w @ (y / n) - target
        sd = np.sqrt(np.sum(2 * (w / (n * eps)) ** 2))
        yield dict(
            rule=name,
            epsilon=eps,
            target=target,
            bias_pp=100 * bias,
            sd_pp=100 * sd,
            rmse_pp=100 * np.hypot(bias, sd),
        )
    sd = np.sqrt(2) / (n.sum() * eps)
    yield dict(
        rule="pooled",
        epsilon=eps,
        target=target,
        bias_pp=0,
        sd_pp=100 * sd,
        rmse_pp=100 * sd,
    )


def projected_mse(n, eps, w, theta, step=0.5, cutoff=3200):
    """Numerical pointwise risk of clipping the weighted estimate to [0,1].

    E[g(Y)] = g(0) + integral from 0 to 1 of 2(x-theta) P(Y>x) dx.
    Use characteristic-function inversion and integrate over x analytically.
    The frequency mesh is tuned to the Figure 3(b) designs.
    """
    n, eps = design(n, eps)
    # Also validate the weights and theta.
    raw = raw_mse(n, eps, w, theta)
    t = np.arange(1, round(cutoff / step) + 1) * step
    cf = np.ones_like(t, dtype=complex)
    for ni, ei, wi in zip(n, eps, w):
        z = t * wi / ni
        cf *= (1 + theta * np.expm1(1j * z)) ** ni / (1 + (z / ei) ** 2)
    # K(t) = integral from 0 to 1 of (x-theta) exp(-itx) dx.
    kernel = 1j * ((1 - theta) * np.exp(-1j * t) + theta) / t + np.expm1(-1j * t) / t**2
    integrand = np.imag(cf * kernel) / t
    at_zero = theta - theta**2 - 1 / 3
    integral = step * (0.5 * (at_zero + integrand[-1]) + integrand[:-1].sum())
    risk = theta**2 + 0.5 - theta + 2 * integral / np.pi
    if not -1e-12 <= risk <= raw + 1e-12:
        raise ArithmeticError("Projection risk outside bounds. Refine the mesh.")
    return risk


def projection():
    for h in (0, 0.5, 1):
        n, eps = BASE_N, budgets(h)
        for theta in THETA:
            for name, w in weights(n, eps).items():
                raw = raw_mse(n, eps, w, theta)
                coarse = projected_mse(n, eps, w, theta, step=1, cutoff=1600)
                fine = projected_mse(n, eps, w, theta)
                yield dict(
                    h=h,
                    theta=theta,
                    rule=name,
                    raw_mse=raw,
                    projected_mse=fine,
                    mesh_change=abs(fine - coarse),
                )


def simulate(table, draws=2_000_000):
    """Common draws across rules for each design, simulated in bounded batches."""
    reference = {(r["h"], r["theta"], r["rule"]): r["projected_mse"] for r in table}
    cases = [(h, t) for h in (0.5, 1) for t in (0, 0.05, 0.5)]
    # Repeat the design with the largest standardized discrepancies independently.
    for seed, reps, designs in [
        (SEED, draws, cases),
        (20261217, 4 * draws, [(0.5, 0.05)]),
    ]:
        rng = np.random.default_rng(seed)
        for h, theta in designs:
            n, eps = BASE_N, budgets(h)
            rules = weights(n, eps)
            matrix = np.stack(list(rules.values()), axis=1)
            total = np.zeros(len(rules))
            squares = np.zeros(len(rules))
            for start in range(0, reps, 250_000):
                shape = (min(250_000, reps - start), len(n))
                y = rng.binomial(n, theta, shape) / n + rng.laplace(size=shape) / (
                    n * eps
                )
                loss = (np.clip(y @ matrix, 0, 1) - theta) ** 2
                total += loss.sum(axis=0)
                squares += (loss**2).sum(axis=0)
            means = total / reps
            errors = np.sqrt((squares / reps - means**2) / (reps - 1))
            for name, mean, se in zip(rules, means, errors):
                numerical = reference[h, theta, name]
                yield dict(
                    h=h,
                    theta=theta,
                    rule=name,
                    draws=reps,
                    seed=seed,
                    mc_mse=mean,
                    se=se,
                    difference_in_se=(mean - numerical) / se,
                )


def check():
    # Common budgets recover sample weights and a single pooled Laplace scale.
    w, scale, _ = pooled(BASE_N, 0.5)
    np.testing.assert_allclose(w, BASE_N / BASE_N.sum())
    np.testing.assert_allclose(scale, 2 / BASE_N.sum())
    # Equal integer sizes, q1=8 and q2 increasing. Both scaled scores equal one.
    ratios = []
    for q2 in (100, 10_000, 1_000_000, 1e10):
        n, eps = [1, 1], np.sqrt([8, q2])
        rules = weights(n, eps)
        ratios.append(
            raw_mse(n, eps, rules["scaled_minimum"])
            / raw_mse(n, eps, rules["inverse_variance"])
        )
    if not (np.all(np.diff(ratios) > 0) and 0 < 9 / 8 - ratios[-1] < 1e-8):
        raise ArithmeticError("The two-center ratios should approach 9/8 from below")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-uci", action="store_true", help="Check counts online")
    parser.add_argument("--simulate", action="store_true", help="Also run Monte Carlo")
    parser.add_argument("--output", type=Path, help="Write CSVs in this directory")
    args = parser.parse_args()
    check()
    data = {
        "pooled": list(assignments()),
        "heart": list(heart(args.verify_uci)),
        "projection": list(projection()),
    }
    np.testing.assert_allclose(
        [r["ratio"] for r in data["pooled"]], [2.14127234, 1.06977862]
    )
    np.testing.assert_allclose(
        [
            r["rmse_pp"]
            for r in data["heart"]
            if r["rule"] in ("inverse_variance", "sample_size", "pooled")
        ],
        [5.116318, 3.074377, 1.537189],
        atol=1e-6,
    )
    change = max(r["mesh_change"] for r in data["projection"])
    if change > 1e-10:
        raise ArithmeticError("Projection quadrature has not stabilized")
    print(f"Maximum absolute MSE change on refinement: {change:.3g}")
    if args.simulate:
        data["simulation"] = list(simulate(data["projection"]))
        for seed in (SEED, 20261217):
            z = max(
                abs(r["difference_in_se"])
                for r in data["simulation"]
                if r["seed"] == seed
            )
            print(f"Seed {seed}: maximum absolute discrepancy in SE units = {z:.3f}")
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        for name, rows in data.items():
            with (args.output / (name + ".csv")).open(
                "w", newline="", encoding="utf-8"
            ) as f:
                writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
                writer.writeheader()
                for row in rows:
                    writer.writerow(
                        {
                            k: f"{v:.12g}" if isinstance(v, float) else v
                            for k, v in row.items()
                        }
                    )
    print("Passed pooled, UCI risk, 9/8 and projection checks.")


if __name__ == "__main__":
    main()
