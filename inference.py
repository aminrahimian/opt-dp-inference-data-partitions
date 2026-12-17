"""One-shot center statistics and a grid-calibrated Gaussian test.

For numerical research. NumPy's random generator and floating-point arithmetic
are not a hardened implementation of differential privacy.
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from estimation.estimate import design, weights

sys.path.insert(0, str(Path(__file__).resolve().parent / "code" / "backend"))
from numerics import huber_k  # noqa: E402
from power_mse_extensions import heterogeneous_lr, types_for  # noqa: E402


def _observations(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty vector of finite observations")
    return x


def _positive(x):
    x = float(x)
    if not np.isfinite(x) or x <= 0:
        raise ValueError("Budgets and effect sizes must be finite and positive")
    return x


def gaussian_release(x, epsilon, delta, rng):
    """Compute T_i for one center under symmetric means +/- delta/2.

    Unit variance, public size and budget. The threshold is tuned for
    local linear power. The analyst can use this same release for the LRT.
    """
    x = _observations(x)
    eps, delta = _positive(epsilon), _positive(delta)
    k = huber_k(len(x) * eps**2)
    return delta * (np.clip(x, -k, k).sum() + rng.laplace(scale=2 * k / eps))


def bernoulli_release(x, epsilon, rng):
    """Compute Y_i for a single center, without projecting its noisy mean."""
    x = _observations(x)
    if not np.isin(x, [0, 1]).all():
        raise ValueError("Only binary observations are allowed")
    return x.mean() + rng.laplace(scale=1 / (len(x) * _positive(epsilon)))


def combine_means(y, n, epsilon, rule="inverse_variance", project=False):
    """Combine released means. Projection applies only to the final estimate."""
    y = _observations(y)
    w = weights(n, epsilon)[rule]
    if y.shape != w.shape:
        raise ValueError("Expected one release per center in design order")
    estimate = float(w @ y)
    return float(np.clip(estimate, 0, 1)) if project else estimate


@dataclass(frozen=True)
class GaussianTest:
    """Grid calibration and center laws in the original center order."""

    laws: tuple
    delta: float
    step: float
    critical_bin: int
    randomization: float
    power: float
    size: float

    def contributions(self, t):
        """Log likelihood ratios for observed T_i, with constant exterior tails."""
        t = _observations(t)
        if len(t) != len(self.laws):
            raise ValueError("Expected one release per center in design order")
        return np.array(
            [law.llr(value / (self.delta * law.k)) for value, law in zip(t, self.laws)]
        )

    def reject(self, t, rng):
        """Use the same rounded log likelihood ratios as the convolution.

        Randomize only at the critical bin. With continuous unrounded inputs
        the rejection probability is approximate because of discretization.
        """
        index = int(np.rint(self.contributions(t) / self.step).sum())
        if index == self.critical_bin:
            return bool(rng.random() < self.randomization)
        return index > self.critical_bin


def calibrate_lrt(n, epsilon, delta=0.2, alpha=0.05, M=1024, Q=16384):
    """Calibrate from public design only for N(-delta/2,1) versus N(delta/2,1).

    M is the number of subintervals per normalized clipped observation.
    Q determines the common log likelihood grid. Check sensitivity to both.
    Calibration cost grows with center sizes, number of centers and grid sizes.
    """
    ns, eps = design(n, epsilon)
    delta = _positive(delta)
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between zero and one")
    if any(not isinstance(v, (int, np.integer)) or v < 2 or v % 2 for v in (M, Q)):
        raise ValueError("M and Q must be positive even integers")
    result, models = heterogeneous_lr(
        types_for(ns, eps), M, Q, mu=delta / 2, alpha=alpha
    )
    lookup = {(law.n, law.epsilon): law for law, count in models}
    step = result["llr_grid_step"]
    return GaussianTest(
        tuple(lookup[n_i, e_i] for n_i, e_i in zip(ns, eps)),
        delta,
        step,
        round(result["grid_center"] / step),
        result["boundary_randomization"],
        result["power"],
        result["size"],
    )


if __name__ == "__main__":
    rng = np.random.default_rng(1729)
    n, eps = [32] * 5 + [8] * 5, [1.0] * 5 + [0.25] * 5
    test = calibrate_lrt(n, eps)
    t = [
        gaussian_release(rng.normal(0.1, 1, size), e, test.delta, rng)
        for size, e in zip(n, eps)
    ]
    print(
        "Calibrated size, power and decision",
        test.size,
        test.power,
        test.reject(t, rng),
    )
    y = [
        bernoulli_release(rng.binomial(1, 0.3, size), e, rng) for size, e in zip(n, eps)
    ]
    print("One projected common-mean estimate", combine_means(y, n, eps, project=True))
