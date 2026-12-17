"""Independent numerical engine for Gaussian location testing.

Written from scratch (does not import the package's numerics.py) so that it can
serve as a cross-check.  Differences from the package kernels:
  * one clipped contribution psi_1(X/k) is discretized by a *moment-preserving
    linear deposit* (mass and first moment of every grid cell are preserved),
    with the two clipping atoms placed exactly at +-1; the package instead rounds
    Gaussian-bin masses to the nearest node;
  * the likelihood-ratio statistic is binned by depositing release *density
    masses* into log-likelihood-ratio bins (no inversion of a monotone curve is
    needed, so non-monotone ratios are handled);
  * Gaussian release noise (zCDP) is supported in addition to Laplace noise.

Conventions (paper notation): X_ij ~ N(theta,1); normalized release
U_i = sum_j psi_1(X_ij/k_i) + noise_i, where noise is Lap(2/eps_i) for pure DP.
Physical statistic  T~_i = k_i U_i  (= T_i / Delta in the paper).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.optimize import brentq
from scipy.signal import lfilter
from scipy.special import erf, ndtr
from scipy.stats import norm


# ----------------------------------------------------------------- analytic
def A(k):
    return erf(np.asarray(k, float) / np.sqrt(2))


@lru_cache(maxsize=100000)
def kstar(q: float) -> float:
    if not (0 < q < np.inf):
        raise ValueError("q must be finite and positive")
    return brentq(
        lambda k: 2 * norm.pdf(k) / k - 2 * ndtr(-k) - 8 / q,
        1e-14,
        40.0,
        xtol=1e-15,
        rtol=1e-15,
    )


def rho(q):
    return float(A(kstar(float(q))))


# ----------------------------------------------------- one clipped contribution
def contribution(k: float, mu: float, M: int, deriv: bool = True):
    """pmf (and d/dmu) of Y = clip(X/k,-1,1), X~N(mu,1), on y_j=-1+2j/M.

    Moment-preserving deposit of the interior density; exact end atoms.
    """
    y = -1 + 2 * np.arange(M + 1) / M
    h = 2.0 / M
    x = k * y
    Ph = ndtr(x - mu)
    ph = norm.pdf(x - mu)
    m = np.diff(Ph)  # cell masses
    M1 = (mu * m - np.diff(ph)) / k  # cell first moments in y units
    r = (M1 - y[:-1] * m) / h  # mass sent to right node
    left = m - r
    p = np.zeros(M + 1)
    p[:-1] += left
    p[1:] += r
    p[0] += ndtr(-k - mu)
    p[-1] += ndtr(mu - k)
    if not deriv:
        return y, p, None
    dph = (x - mu) * ph  # d/dmu phi(x-mu)
    dm = -np.diff(ph)
    dM1 = (m + mu * dm - np.diff(dph)) / k
    dr = (dM1 - y[:-1] * dm) / h
    dl = dm - dr
    dp = np.zeros(M + 1)
    dp[:-1] += dl
    dp[1:] += dr
    dp[0] += -norm.pdf(k + mu)
    dp[-1] += norm.pdf(mu - k)
    return y, p, dp


def nfold(p, dp, n: int, trim: float = 1e-15):
    """pmf of the n-fold sum (and its mu-derivative) via FFT; grid -n..n."""
    M = len(p) - 1
    length = n * M + 1
    L = next_fast_len(length)
    fp = rfft(p, L)
    pn = irfft(fp**n, L)[:length]
    dpn = None
    if dp is not None:
        dpn = n * irfft(fp ** (n - 1) * rfft(dp, L), L)[:length] if n > 1 else dp.copy()
    pn = np.maximum(pn, 0.0)
    cs = np.cumsum(pn)
    lo = int(np.searchsorted(cs, trim))
    hi = int(np.searchsorted(cs, cs[-1] - trim)) + 1
    pn[:lo] = 0
    pn[hi:] = 0
    s = pn.sum()
    pn /= s
    if dpn is not None:
        dpn[:lo] = 0
        dpn[hi:] = 0
        dpn /= s
        dpn -= pn * dpn.sum()
    x = -n + np.arange(length) * (2.0 / M)
    return x, pn, dpn


# --------------------------------------------------------------- release laws
class LaplaceRelease:
    """Release U = S + Lap(beta) with S on a uniform grid in [-n, n].

    Stores density f and its mu-derivative df at the grid nodes, plus the
    exponential tails beyond +-n (where the likelihood ratio is constant).
    """

    def __init__(self, x, p, dp, beta):
        self.x, self.beta = x, beta
        h = x[1] - x[0]
        self.h = h
        r = np.exp(-h / beta)
        fw = lfilter([1.0], [1.0, -r], p)
        bw = lfilter([1.0], [1.0, -r], p[::-1])[::-1]
        self.f = (fw + bw - p) / (2 * beta)
        if dp is not None:
            dfw = lfilter([1.0], [1.0, -r], dp)
            dbw = lfilter([1.0], [1.0, -r], dp[::-1])[::-1]
            self.df = (dfw + dbw - dp) / (2 * beta)
        else:
            self.df = None
        # cell masses: trapezoid interior + analytic tails attached to end nodes
        w = np.full(len(x), h)
        w[0] = w[-1] = h / 2
        mass = self.f * w
        mass[0] += beta * self.f[0]
        mass[-1] += beta * self.f[-1]
        self.norm_err = mass.sum() - 1
        self.mass = mass / mass.sum()

    def fisher(self):
        h, beta = self.h, self.beta
        f, df = self.f, self.df
        good = f > 1e-300
        w = np.full(len(f), h)
        w[0] = w[-1] = h / 2
        val = np.sum((df[good] ** 2 / f[good]) * w[good])
        val += beta * (df[0] ** 2 / f[0] + df[-1] ** 2 / f[-1])
        return float(val)

    def tail_masses(self):
        """P(U > n) and P(U < -n)."""
        return self.beta * self.f[-1] / (1 + self.norm_err), self.beta * self.f[0] / (
            1 + self.norm_err
        )


class GaussianRelease:
    """Release U = S + N(0, sigma^2); grid extended by `pad` noise SDs."""

    def __init__(self, x, p, dp, sigma, pad=12.0):
        h = x[1] - x[0]
        ext = int(np.ceil(pad * sigma / h))
        xx = np.r_[
            x[0] - h * np.arange(ext, 0, -1), x, x[-1] + h * np.arange(1, ext + 1)
        ]
        pp = np.r_[np.zeros(ext), p, np.zeros(ext)]
        ker_x = h * np.arange(-ext, ext + 1)
        ker = norm.pdf(ker_x, scale=sigma)
        L = next_fast_len(len(pp) + len(ker) - 1)
        fk = rfft(ker, L)
        f = irfft(rfft(pp, L) * fk, L)[ext : ext + len(pp)]
        self.x, self.h, self.sigma = xx, h, sigma
        self.f = np.maximum(f, 1e-320)
        if dp is not None:
            dpp = np.r_[np.zeros(ext), dp, np.zeros(ext)]
            self.df = irfft(rfft(dpp, L) * fk, L)[ext : ext + len(pp)]
        else:
            self.df = None
        mass = self.f * h
        self.norm_err = mass.sum() - 1
        self.mass = mass / mass.sum()

    def fisher(self):
        good = self.f > 1e-14
        return float(np.sum(self.df[good] ** 2 / self.f[good]) * self.h)


def make_release(n, k, eps, mu, M, noise="laplace", sigma=None, deriv=True):
    """Discretize the normalized release law. Gaussian noise uses the given SD."""
    if n <= 0 or k <= 0 or eps <= 0 or M < 2:
        raise ValueError("Positive n, k, epsilon and M>=2 are required")
    if noise not in ("laplace", "gaussian"):
        raise ValueError("noise must be laplace or gaussian")
    if noise == "gaussian" and (sigma is None or sigma <= 0):
        raise ValueError("Supply a positive Gaussian standard deviation")
    _, p, dp = contribution(k, mu, M, deriv)
    x, pn, dpn = nfold(p, dp, n)
    if noise == "laplace":
        return LaplaceRelease(x, pn, dpn, 2.0 / eps)
    return GaussianRelease(x, pn, dpn, sigma)


# ------------------------------------------------------------- calibration
def np_calibrate(p0, p1, alpha=0.05):
    """Randomized upper-tail test on a common ordered lattice (index order)."""
    if not 0 < alpha < 1:
        raise ValueError("Use a significance level strictly between 0 and 1")
    t0 = np.cumsum(p0[::-1])[::-1]
    t1 = np.cumsum(p1[::-1])[::-1]
    j = int(np.flatnonzero(t0 >= alpha)[-1])
    a0 = t0[j + 1] if j + 1 < len(p0) else 0.0
    a1 = t1[j + 1] if j + 1 < len(p1) else 0.0
    g = (alpha - a0) / p0[j] if p0[j] > 0 else 0.0
    g = min(max(g, 0.0), 1.0)
    return dict(power=float(a1 + g * p1[j]), size=float(a0 + g * p0[j]), j=j, gamma=g)


def llr_span(rel0, rel1, tail=1e-10):
    """Range of log f1/f0 over grid points carrying non-negligible mass."""
    ell = np.log(rel1.f) - np.log(rel0.f)
    if isinstance(rel0, LaplaceRelease):
        # Bounded location mixtures with Laplace noise have constant
        # likelihood ratios on the tails. Keep the two endpoint atoms.
        return float(ell.min()), float(ell.max())
    c0 = np.cumsum(rel0.mass)
    c1 = np.cumsum(rel1.mass)
    keep = ((c0 > tail) | (c1 > tail)) & ((c0 < 1 - tail) | (c1 < 1 - tail))
    # Both densities must be resolvable above FFT roundoff. Otherwise
    # a single machine-zero tail can span hundreds of spurious log units.
    keep &= (rel0.f > 1.0e-15) & (rel1.f > 1.0e-15)
    return float(ell[keep].min()), float(ell[keep].max())


def llr_pmfs(rel0, rel1, delta):
    """pmfs of the binned log-likelihood ratio log f1/f0 under H0 and H1.

    Values outside the range carrying non-negligible mass (far numerical tails
    of Gaussian-noise releases) are clipped to that range.
    """
    ell = np.log(rel1.f) - np.log(rel0.f)
    lo_, hi_ = llr_span(rel0, rel1)
    ell = np.clip(ell, lo_, hi_)
    idx = np.rint(ell / delta).astype(np.int64)
    lo = idx.min()
    size = idx.max() - lo + 1
    q0 = np.bincount(idx - lo, weights=rel0.mass, minlength=size)
    q1 = np.bincount(idx - lo, weights=rel1.mass, minlength=size)
    return q0, q1, int(lo), ell


def convolve_types(pmfs):
    """pmfs: list of (q, lo, count). Returns summed pmf and its lowest index."""
    tot_len = sum((len(q) - 1) * c for q, lo, c in pmfs) + 1
    tot_lo = sum(lo * c for q, lo, c in pmfs)
    L = next_fast_len(tot_len)
    ft = np.ones(L // 2 + 1, complex)
    for q, lo, c in pmfs:
        ft *= rfft(q, L) ** c
    out = np.maximum(irfft(ft, L)[:tot_len], 0.0)
    return out / out.sum(), tot_lo


def lrt_power(types, delta, alpha=0.05):
    """types: list of (rel0, rel1, count). Power with size calibrated on the lattice."""
    P0, P1 = [], []
    for rel0, rel1, c in types:
        q0, q1, lo, _ = llr_pmfs(rel0, rel1, delta)
        P0.append((q0, lo, c))
        P1.append((q1, lo, c))
    s0, lo0 = convolve_types(P0)
    s1, lo1 = convolve_types(P1)
    assert lo0 == lo1
    result = np_calibrate(s0, s1, alpha)
    result["cutoff"] = (lo0 + result["j"] + 0.5 - result["gamma"]) * delta
    return result


# ---------------------------------------------- linear statistics of releases
def physical_density(rel, k, weight, H, clip=False, n=None):
    """Mass vector of weight*k*U (or weight*k*clip(U,-n,n)) on the lattice H*Z.

    Returns (mass, lowest lattice index).  Continuous parts are deposited by
    linear interpolation; the Laplace tails are expanded explicitly unless
    `clip` (then tail mass sits at the clipping atoms).
    """
    scale = weight * k
    if scale <= 0 or H <= 0:
        raise ValueError("physical_density uses positive coefficients and spacing")
    x = rel.x * scale
    if clip and isinstance(rel, GaussianRelease):
        if n is None:
            raise ValueError("Pass n when clipping a Gaussian release")
        x = np.clip(x, -n * scale, n * scale)
    mass = rel.mass.copy()
    if isinstance(rel, LaplaceRelease) and not clip:
        # expand exponential tails explicitly over 45 noise scales
        beta = rel.beta * scale
        hstep = H
        nt = int(np.ceil(45 * beta / hstep))
        tt = hstep * (np.arange(nt) + 0.5)  # midpoint cells
        up_mass_total, lo_mass_total = rel.tail_masses()
        # remove tail mass attached to end nodes, re-add as explicit tail cells
        mass[-1] -= up_mass_total
        mass[0] -= lo_mass_total
        tail_w = np.exp(-tt / beta)
        tail_w /= tail_w.sum()
        x = np.r_[x[0] - tt[::-1], x, x[-1] + tt]
        mass = np.r_[lo_mass_total * tail_w[::-1], mass, up_mass_total * tail_w]
    pos = x / H
    j = np.floor(pos).astype(np.int64)
    w = pos - j
    lo = j.min()
    size = j.max() - lo + 2
    out = np.bincount(j - lo, weights=mass * (1 - w), minlength=size)
    out += np.bincount(j - lo + 1, weights=mass * w, minlength=size)
    return out / out.sum(), int(lo)


def linear_power(types0, types1, H, alpha=0.05):
    """types: lists of (mass, lo, count) under H0 and H1 on lattice H*Z."""
    s0, lo0 = convolve_types(types0)
    s1, lo1 = convolve_types(types1)

    # align on a common index range
    a = min(lo0, lo1)
    L = max(lo0 + len(s0), lo1 + len(s1)) - a
    p0 = np.zeros(L)
    p1 = np.zeros(L)
    p0[lo0 - a : lo0 - a + len(s0)] = s0
    p1[lo1 - a : lo1 - a + len(s1)] = s1
    result = np_calibrate(p0, p1, alpha)
    result["cutoff"] = (a + result["j"] + 0.5 - result["gamma"]) * H
    return result
